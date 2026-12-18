"""Compact 학생의 직접 MAPPO. CLM/모방 데이터/Teacher checkpoint를 로드하지 않는다.

Actor: public x[929]를 기존 build(**cfg)로 압축. Critic: native global state[589]
+ 학습 선수 slot one-hot[11] + selected-team flag[1]. Critic 입력은 Actor에 전달하지 않는다.
Teacher와 같은 goal-difference 보상, GAE, clipped PPO, MSE critic, 이전 정책 KL을 사용한다.
새로 학습하는 receiver는 PASS에 조건부인 categorical latent action으로 PPO에 포함한다.
"""

import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .clm_mdn import FEAT_DIM, IS_GK, NUM_DIM
from .mappo_objective import clipped_policy_loss, generalized_advantages
from .student import build, MX, X

GLOBAL_DIM = 589
CRITIC_DIM = GLOBAL_DIM + 12


def receiver_mask(x):
    """유효한 자기 팀 비자기 선수 + none. 같은 위치의 대상은 방향을 정할 수 없어 제외한다."""
    entity = x[:, 120:736].reshape(-1, 22, 28)[:, :11]
    relative = x[:, 10:120].reshape(-1, 22, 5)[:, :11]
    valid = ((entity[..., 13] > 0.5) & (entity[..., 14] < 0.5)
             & (relative[..., 4] > 0.5) & (relative[..., :2].square().sum(-1) > 1e-12))
    return torch.cat([valid, torch.ones_like(valid[:, :1])], -1)


def snap_receiver(raw_actions, intent, receiver, x):
    """선택한 PASS 대상 쪽으로 force 방향만 변환한다. likelihood에는 변환 전 raw action을 쓴다."""
    ctrl = raw_actions.clamp(-1, 1).clone()
    rows = ((intent == 2) & (receiver < 11)).nonzero()[:, 0]
    if len(rows):
        relative = x[:, 10:120].reshape(-1, 22, 5)
        vector = relative[rows, receiver[rows], :2]
        unit = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        magnitude = ctrl[rows, 2:4].norm(dim=-1, keepdim=True)
        ctrl[rows, 2:4] = unit * magnitude
    return ctrl.clamp(-1, 1)


class StudentRLPolicy:
    def __init__(self, a):
        self.a = a
        self.dev = os.environ.get("COMPACT_TORCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        torch.manual_seed(a.seed)
        self.gen = torch.Generator(device=self.dev).manual_seed(a.seed)
        self.rl_dir = Path(a.rl_dir)
        self.rl_dir.mkdir(parents=True, exist_ok=True)
        self.student_dir = Path(a.student)
        ck = torch.load(self.student_dir / "best.pt", map_location="cpu", weights_only=False)
        self.model = build(**ck["cfg"]).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.kdims = ck["kdims"].to(self.dev).bool()
        self.kconst = ck["kconst"].to(self.dev).float()
        self.move_logstd = nn.Parameter(torch.full((4,), math.log(a.move_std), device=self.dev))
        self.critic = nn.Sequential(nn.Linear(CRITIC_DIM, 512), nn.GELU(), nn.LayerNorm(512),
                                    nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 1)).to(self.dev)
        self.actor_parameters = list(self.model.parameters()) + [self.move_logstd]
        self.opt_actor = torch.optim.Adam(self.actor_parameters, lr=a.lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=a.lr_critic)
        self.steps, self.updates, self.reward_sum = 0, 0, 0.0
        latest = self.rl_dir / "latest.pt"
        if latest.exists():
            state = torch.load(latest, map_location=self.dev, weights_only=False)
            if state["cfg"] != self.model.cfg:
                raise ValueError("Resume model cfg differs from the initialized student")
            self.model.load_state_dict(state["model"])
            self.critic.load_state_dict(state["critic"])
            with torch.no_grad():
                self.move_logstd.copy_(state["move_logstd"])
            self.opt_actor.load_state_dict(state["opt_actor"])
            self.opt_critic.load_state_dict(state["opt_critic"])
            self.updates = state["updates"]
            self.gen.set_state(state["generator_state"].cpu())
        # round-start 정책은 같은 component 순서를 유지하므로 matched KL bound를 쓴다.
        self.reference = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.reference_logstd = self.move_logstd.detach().clone()
        self.pending, self.streams = {}, {}
        self.t0 = time.time()
        self.log = (self.rl_dir / "rl_log.jsonl").open("a")

    def critic_inputs(self, ids, req):
        global_state = np.asarray(req["critic_global"], np.float32)[ids // 22]
        if global_state.shape != (len(ids), GLOBAL_DIM):
            raise ValueError(f"Expected native critic global width {GLOBAL_DIM}, got {global_state.shape}")
        slots = np.eye(11, dtype=np.float32)[ids % 11]
        team = np.asarray(req["learned_team"], np.int64)[ids // 22]
        flag = (1 - team).astype(np.float32)[:, None]
        return torch.as_tensor(np.concatenate([global_state, slots, flag], -1), device=self.dev)

    def distributions(self, x, allow, model=None):
        intent, move, kick, receiver = (model or self.model)(x)
        log_intent = torch.log_softmax(intent.masked_fill(~allow, -1e9), -1)
        log_receiver = torch.log_softmax(receiver.masked_fill(~receiver_mask(x), -1e9), -1)
        return log_intent, move, kick, log_receiver

    def logp(self, x, allow, intent, action, receiver, model=None, logstd=None, *, distribution=None):
        lp, move, (kl, km, ks), rec = (self.distributions(x, allow, model)
                                      if distribution is None else distribution)
        ls = self.move_logstd if logstd is None else logstd
        result = lp.gather(1, intent[:, None])[:, 0]
        rows = (intent == 0).nonzero()[:, 0]
        if len(rows):
            z = (action[rows, :4] - move[rows]) / ls.exp()
            result = result.index_add(0, rows, (-0.5 * z.square() - ls - 0.9189385332046727).sum(-1))
        rows = (intent != 0).nonzero()[:, 0]
        if len(rows):
            c = intent[rows] - 1
            mu, sigma = km[rows, c], ks[rows, c]
            z = (action[rows, None] - mu) / sigma.exp()
            component = ((-0.5 * z.square() - sigma - 0.9189385332046727)
                         * self.kdims[intent[rows], None]).sum(-1)
            result = result.index_add(0, rows, (torch.log_softmax(kl[rows, c], -1) + component).logsumexp(-1))
        rows = (intent == 2).nonzero()[:, 0]
        if len(rows):
            result = result.index_add(0, rows, rec[rows, receiver[rows]])
        return result

    def reference_kl(self, x, allow, *, distribution=None, frozen=None):
        lp, move, (kl, km, ks), rec = (self.distributions(x, allow) if distribution is None else distribution)
        with torch.no_grad():
            lq, move_ref, (ql, qm, qs), ref_rec = (self.distributions(x, allow, self.reference)
                                                  if frozen is None else frozen)
        probability = lp.exp()
        result = (probability * (lp - lq)).sum(-1)
        ls, ref_ls = self.move_logstd, self.reference_logstd
        gaussian = (ref_ls - ls + ((2 * ls).exp() + (move - move_ref).square())
                    / (2 * (2 * ref_ls).exp()) - 0.5).sum(-1)
        result = result + probability[:, 0] * gaussian
        lw, lq_w = torch.log_softmax(kl, -1), torch.log_softmax(ql, -1)
        component = ((qs - ks + ((2 * ks).exp() + (km - qm).square())
                      / (2 * (2 * qs).exp()) - 0.5) * self.kdims[None, 1:, None]).sum(-1)
        kick_kl = (lw.exp() * (lw - lq_w + component)).sum(-1)
        result = result + (probability[:, 1:] * kick_kl).sum(-1)
        return result + probability[:, 2] * (rec.exp() * (rec - ref_rec)).sum(-1)

    def close_pending(self, req):
        for pid, row in self.pending.items():
            b = pid // 22
            row["r"], row["d"] = float(req["reward"][b]), bool(req["done"][b])
            self.streams.setdefault(pid, []).append(row)
        self.pending = {}
        self.reward_sum += float(np.sum(req["reward"]))

    def decide(self, req):
        self.close_pending(req)
        n = len(req["move_x"])
        ids = np.concatenate([req["who_ids"], req["only_ids"]]).astype(np.int64)
        parts = []
        if n:
            parts.append(np.concatenate([req["move_x"], req["kick_x"][:, NUM_DIM:FEAT_DIM]], -1))
        if len(req["only_x"]):
            parts.append(np.concatenate([req["only_x"], req["only_hist"]], -1))
        if not len(ids):
            return {"intent": np.zeros(0, np.int64), "prob": np.zeros((0, 6), np.float32), "ctrl": np.zeros((0, 7), np.float32)}
        x = torch.as_tensor(np.concatenate(parts), device=self.dev, dtype=torch.float32)
        if x.shape != (len(ids), X):
            raise ValueError("Student RL requires move_context and no move_prev")
        allow = torch.zeros(len(ids), 6, dtype=torch.bool, device=self.dev)
        allow[:n] = torch.as_tensor(req["hints"], device=self.dev)
        allow[:, 0] = True
        extra = self.critic_inputs(ids, req)
        with torch.no_grad():
            values = self.critic(extra)[:, 0]
        bootstrap = {int(pid): float(values[i]) for i, pid in enumerate(ids)}
        cuts = np.asarray(req["cut"], bool)
        for pid, rows in self.streams.items():
            if cuts[pid // 22] and rows and not rows[-1]["d"]:
                rows[-1]["boot"] = bootstrap.get(pid, float(rows[-1]["v"]))
        if not self.a.rl_eval and self.steps and self.steps % self.a.rl_rollout == 0:
            self.update(bootstrap)
        with torch.no_grad():
            lp, move, (kl, km, ks), rec = self.distributions(x, allow)
            intent = torch.multinomial(lp.exp(), 1, generator=self.gen)[:, 0]
            action = torch.zeros(len(ids), 7, device=self.dev)
            action[:, 4] = -1
            action[:, :4] = move + self.move_logstd.exp() * torch.randn(move.shape, generator=self.gen, device=self.dev)
            rows = (intent != 0).nonzero()[:, 0]
            if len(rows):
                c = intent[rows] - 1
                component = torch.multinomial(torch.softmax(kl[rows, c], -1), 1, generator=self.gen)[:, 0]
                mean, sigma = km[rows, c, component], ks[rows, c, component]
                draw = mean + sigma.exp() * torch.randn(mean.shape, generator=self.gen, device=self.dev)
                action[rows] = torch.where(self.kdims[intent[rows]], draw, self.kconst[intent[rows]])
            receiver = torch.full_like(intent, 11)
            rows = (intent == 2).nonzero()[:, 0]
            if len(rows):
                receiver[rows] = torch.multinomial(rec[rows].exp(), 1, generator=self.gen)[:, 0]
            logp = self.logp(x, allow, intent, action, receiver)
            values = self.critic(extra)[:, 0]
            for i, pid in enumerate(ids):
                if self.a.rl_eval or x[i, IS_GK] > 0.5 or cuts[pid // 22]:
                    continue
                self.pending[int(pid)] = {"x": x[i], "allow": allow[i], "intent": intent[i], "action": action[i],
                                          "receiver": receiver[i], "lp": logp[i], "v": values[i], "extra": extra[i]}
            ctrl = snap_receiver(action, intent, receiver, x)
        self.steps += 1
        return {"intent": intent[:n].cpu().numpy(), "prob": lp[:n].exp().cpu().numpy(), "ctrl": ctrl.cpu().numpy()}

    def update(self, bootstrap):
        rows, advantages, returns = [], [], []
        for pid, transitions in self.streams.items():
            if not transitions:
                continue
            adv = generalized_advantages(transitions, bootstrap.get(pid, 0.0), self.a.gamma, self.a.lam)
            rows.extend(transitions)
            advantages.extend(adv)
            returns.extend(float(row["v"]) + value for row, value in zip(transitions, adv))
        self.streams = {}
        if not rows:
            return
        stack = lambda key: torch.stack([row[key] for row in rows])
        x, allow, intent, action, receiver, old, extra = [stack(k) for k in
                ("x", "allow", "intent", "action", "receiver", "lp", "extra")]
        adv = torch.as_tensor(np.asarray(advantages), device=self.dev)
        ret = torch.as_tensor(np.asarray(returns), device=self.dev, dtype=torch.float32)
        normalized = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else torch.zeros_like(adv)
        actor_enabled = self.updates >= self.a.critic_warmup
        stats = {key: [] for key in ("pi", "v", "kl_ref", "clipfrac", "approx_kl", "receiver_grad_norm")}
        stop = False
        for _ in range(self.a.ppo_epochs):
            if stop:
                break
            for index in torch.randperm(len(rows), device=self.dev).split(self.a.minibatch):
                predicted = self.critic(extra[index])[:, 0]
                loss_v = (predicted - ret[index]).square().mean()
                if not torch.isfinite(loss_v):
                    raise FloatingPointError("Nonfinite MAPPO critic loss")
                self.opt_critic.zero_grad()
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_critic.step()
                stats["v"].append(float(loss_v.detach()))
                if not actor_enabled:
                    continue
                logp = self.logp(x[index], allow[index], intent[index], action[index], receiver[index])
                approx = float((old[index] - logp).mean().detach())
                if self.a.target_kl > 0 and abs(approx) > 1.5 * self.a.target_kl:
                    stop = True
                    break
                policy_loss, ratio = clipped_policy_loss(logp, old[index], normalized[index], self.a.clip)
                kl = self.reference_kl(x[index], allow[index]).mean()
                loss = policy_loss + self.a.kl_coef * kl
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite MAPPO actor loss")
                self.opt_actor.zero_grad()
                loss.backward()
                receiver_grad = self.model.receiver_query.weight.grad
                if receiver_grad is not None:
                    stats["receiver_grad_norm"].append(float(receiver_grad.norm()))
                torch.nn.utils.clip_grad_norm_(self.actor_parameters, 1.0)
                self.opt_actor.step()
                # 학습하는 탐색 분산의 수치 범위를 제한한다.
                with torch.no_grad():
                    self.move_logstd.clamp_(-6, 1)
                stats["pi"].append(float(policy_loss.detach()))
                stats["kl_ref"].append(float(kl.detach()))
                stats["clipfrac"].append(float(((ratio.detach() - 1).abs() > self.a.clip).float().mean()))
                stats["approx_kl"].append(approx)
        self.updates += 1
        record = {"update": self.updates, "samples": len(rows), "actor": actor_enabled,
                  "reward_sum_round": self.reward_sum, "ret_mean": float(ret.mean()), "actor_steps": len(stats["pi"]),
                  "early_stop": stop, "move_std": self.move_logstd.exp().detach().cpu().tolist(),
                  "sec": round(time.time() - self.t0, 2),
                  **{k: float(np.mean(v)) if v else None for k, v in stats.items()}}
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()
        print(json.dumps(record), flush=True)
        self.save()

    def finalize(self, req):
        """마지막 world.step 보상을 회수한다. budget cut은 현재 Critic으로 bootstrap한다."""
        if self.a.rl_eval:
            return
        self.close_pending(req)
        ids = np.asarray(list(self.streams), np.int64)
        with torch.no_grad():
            values = self.critic(self.critic_inputs(ids, req))[:, 0] if len(ids) else []
        self.update({int(pid): float(values[i]) for i, pid in enumerate(ids)})
        self.save()

    def save(self):
        state = {"model": self.model.state_dict(), "cfg": self.model.cfg, "critic": self.critic.state_dict(),
                 "move_logstd": self.move_logstd.detach(), "opt_actor": self.opt_actor.state_dict(),
                 "opt_critic": self.opt_critic.state_dict(), "updates": self.updates,
                 "kdims": self.kdims, "kconst": self.kconst, "generator_state": self.gen.get_state(),
                 "receiver_sampling": True, "initialization": "random unless an initial student checkpoint was supplied"}
        temporary = self.rl_dir / "latest.tmp.pt"
        torch.save(state, temporary)
        temporary.replace(self.rl_dir / "latest.pt")
        deploy = {key: state[key] for key in ("model", "cfg", "move_logstd", "kdims", "kconst", "receiver_sampling")}
        temporary = self.student_dir / "best.tmp.pt"
        torch.save(deploy, temporary)
        temporary.replace(self.student_dir / "best.pt")  # latest policy export; no best-evaluation claim

    def finish(self):
        if not self.a.rl_eval:
            # 정상 종료는 finalize를 쓴다. EOF에서는 미완료 pending 보상을 만들지 않는다.
            self.update({pid: float(row["v"]) for pid, row in self.pending.items()})
            self.save()
