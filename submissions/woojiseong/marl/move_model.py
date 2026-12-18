#!/usr/bin/env python3
"""Movement model: continuous controls of MOVE rows from exact simulator numbers, no language model.

Rows come straight from `rule_tactics simulate --full` traces. The rule always leaves launch = -1 and spin = 0 on
MOVE, so the model is a mixture of K diagonal Gaussians over move (2) and force_to_ball (2, a body-facing target).
Inputs: clm_mdn.numeric_features (spec block), the own-team tactic, the hint. Players who could have played the ball but chose
MOVE are rare and move differently, so all of them are kept and weighted by --near_weight.

  CUDA_VISIBLE_DEVICES=1 Base/CLM/.venv/bin/python -m Tools.marl_rl.move_model --output Running_Labs/clm_mdn_10hz/move
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .clm_mdn import CONTROLS, GEOM_DIM, IS_GK, NUM_DIM, TACTICS, history_features, mdn_nll, numeric_features
from .spec_obs import load_trace

TARGET = (0, 1, 2, 3)
ENT0, ENT_N, ENT_W = GEOM_DIM, 22, 28   # spec entity block inside numeric_features
KEYS = ("direction", "players", "player_velocity", "ball", "ball_velocity", "on_pitch", "hint", "intent", "action", "plans",
        "possessor", "possession_team", "control_ticks", "contact_actor", "restart", "restart_team", "live", "tick",
        "half_end", "score")
CONTEXT = 21
TACTIC_HINT = 5 + 6            # own-team tactic one-hot + hint (the opponent tactic is not observable)


def move_context(t, f, j):
    """[n, CONTEXT] game context the MOVE input lacked: possession / carrier / restart state and ages (history_features
    without the own-intent one-hot), the ball carrier relative to me, and my distance rank to the ball in my team."""
    f, j = np.asarray(f), np.asarray(j)
    n, team = len(f), j // 11
    hist = history_features(t, f, j)[:, 18:]                      # 10 columns
    d = t["direction"][f, team].astype(np.float32)[:, None]
    pos, vel = t["players"][f], t["player_velocity"][f]
    row = np.arange(n)
    ps = t["possessor"][f]
    has = ps >= 0
    psi = np.maximum(ps, 0)
    prel = np.where(has[:, None], (pos[row, psi] - pos[row, j]) * d / 52.5, 0.0)
    pvel = np.where(has[:, None], vel[row, psi] * d / 10.0, 0.0)
    popp = (has & (psi // 11 != team)).astype(np.float32)
    rst = (t["restart"][f] > 0).astype(np.float32)
    rown = ((t["restart"][f] > 0) & (t["restart_team"][f] == team)).astype(np.float32)
    own = (np.arange(22)[None] // 11 == team[:, None]) & t["on_pitch"][f]
    db = np.linalg.norm(pos - t["ball"][f][:, None, :2], axis=-1)
    db = np.where(own, db, np.inf)
    rank = (db < db[row, j][:, None]).sum(-1)
    onehot = np.stack([rank == 0, rank == 1, rank >= 2], -1).astype(np.float32)
    return np.concatenate([hist, prel, pvel, popp[:, None], rst[:, None], rown[:, None], onehot,
                           np.minimum(db[row, j], 60.0)[:, None] / 52.5], -1).astype(np.float32)


def prev_actions(action, f, j, H):
    """[n, 4H] the player's own move/force_to_ball controls of the previous H frames (newest first, 0 before frame 0)."""
    out = [np.where((f - k >= 0)[:, None], action[np.maximum(f - k, 0), j][:, :4], 0.0) for k in range(1, H + 1)]
    return np.concatenate(out, -1).astype(np.float32) if H else np.zeros((len(f), 0), np.float32)


def rows_of(path, frames_every, per_frame, rng, prev=0, sampler=None, context=False):
    """All near-ball MOVE rows plus per_frame sampled MOVE-only players every frames_every-th frame."""
    t = load_trace(path, ("hint", "intent", "action", "plans", "rule_intent"))
    # DAgger traces (closed_loop --dagger_out): intent = what was played (history features), rule_intent = label
    move = (t.get("rule_intent", t["intent"]) == 0) & t["on_pitch"]
    near = t["hint"][..., 1:].any(-1)
    f, j = np.nonzero(move & near)
    out_f, out_j = [f], [j]
    for k in range(0, len(move), frames_every):
        rest = np.flatnonzero(move[k] & ~near[k])
        pick = rng.choice(rest, min(per_frame, len(rest)), replace=False)
        if context:   # always keep each team's two players nearest the ball (pressers / chasers are rare otherwise)
            db = np.linalg.norm(t["players"][k] - t["ball"][k, :2], axis=-1)
            extra = [q for tm in (0, 1) for q in (np.argsort(np.where(np.arange(22) // 11 == tm, db, np.inf))[:2])
                     if move[k, q] and not near[k, q] and q not in pick]
            pick = np.concatenate([pick, np.array(extra, np.int64)])
        out_f.append(np.full(len(pick), k)); out_j.append(pick)
    f, j = np.concatenate(out_f), np.concatenate(out_j)
    plans = np.array([TACTICS.index(str(p)) for p in t["plans"]])
    team = j // 11
    tactic = np.eye(5, dtype=np.float32)[plans[team]]
    x = np.concatenate([numeric_features(t, f, j), tactic, t["hint"][f, j].astype(np.float32),
                        prev_actions(t["action"], f, j, prev)] + ([move_context(t, f, j)] if context else []), -1)
    if sampler is None:
        return x, t["action"][f, j][:, TARGET], near[f, j]
    # The model's own draws at the previous frames (what closed-loop feeds back), instead of the rule's controls.
    own = []
    for k in range(1, prev + 1):
        fk = np.maximum(f - k, 0)
        xk = np.concatenate([numeric_features(t, fk, j), tactic, t["hint"][fk, j].astype(np.float32)], -1)
        own.append(np.where((f - k >= 0)[:, None], sampler(xk), 0.0))
    return x, t["action"][f, j][:, TARGET], near[f, j], np.concatenate(own, -1).astype(np.float32)


def load_split(traces, split, frames_every, per_frame, seed, prev=0, sampler=None, context=False):
    """split "all" = every file of the directory (DAgger traces)."""
    want = {"train": (0, 1), "validation": (2,), "test": (3,)}.get(split)
    parts = [rows_of(p, frames_every, per_frame, np.random.default_rng([seed, i]), prev, sampler, context)
             for i, p in enumerate(sorted(Path(traces).glob("*.npz"))) if want is None or int(p.stem.split("__")[2]) in want]
    return [np.concatenate(c) for c in zip(*parts)]


BALL_PATH = 12
REACH_SPEED = 7.0                      # m/s, player speed used for the reach-time estimate
REACH_T = np.linspace(0.1, 3.0, 30)    # s, look-ahead grid along the ball's straight path


def ball_path_features(x):
    """[n, BALL_PATH] where the ball is going, computed from the input only (attack frame, straight-line ball path):
    closest approach of the ball path to me (distance, time, point), ball speed, approaching flag, and the earliest
    time I / the nearest teammate / the nearest opponent can reach the path at REACH_SPEED, whether I am first, and
    the path point where I reach it."""
    import torch
    n = len(x)
    b = x[:, 4:6] * 52.5                                  # ball relative to me (m)
    v = x[:, 7:9] * 30.0                                  # ball velocity (m/s)
    vv = (v * v).sum(-1).clamp_min(1e-6)
    t_star = (-(b * v).sum(-1) / vv).clamp(0.0, 3.0)
    close = b + v * t_star[:, None]
    speed = vv.sqrt()
    approaching = ((b * v).sum(-1) < 0).float()
    tg = torch.as_tensor(REACH_T, dtype=x.dtype, device=x.device)
    path = b[:, None] + v[:, None] * tg[None, :, None]    # [n, T, 2] ball positions relative to me
    rel = x[:, 10:120].view(n, 22, 5)
    pos, on = rel[..., :2] * 52.5, rel[..., 4] > 0.5      # players relative to me (my own slot is 0)
    dist = (path[:, None] - pos[:, :, None]).norm(dim=-1)  # [n, 22, T]
    ok = dist <= REACH_SPEED * tg
    first = torch.where(ok.any(-1), ok.float().argmax(-1), torch.full_like(ok[..., 0], len(REACH_T) - 1, dtype=torch.long))
    reach = tg[first]                                      # [n, 22] earliest reach time (capped at 3 s)
    # my own row: the own-team row at relative position 0 (no roster-slot identity in the input)
    self_slot = torch.where(on[:, :11], pos[:, :11].norm(dim=-1), torch.full_like(pos[:, :11, 0], 1e9)).argmin(-1)
    me = torch.arange(11, device=x.device)[None] == self_slot[:, None]
    my_t = reach[torch.arange(n), self_slot]
    big = torch.full_like(reach[:, :11], 9.0)
    mate = torch.where(on[:, :11] & ~me, reach[:, :11], big).min(-1).values
    opp = torch.where(on[:, 11:], reach[:, 11:], big[:, :11]).min(-1).values
    my_pt = path[torch.arange(n), first[torch.arange(n), self_slot]]
    return torch.stack([close.norm(dim=-1) / 10.0, t_star / 3.0, close[:, 0] / 52.5, close[:, 1] / 52.5, approaching,
                        speed / 30.0, my_t / 3.0, mate.clamp(max=3.0) / 3.0, opp.clamp(max=3.0) / 3.0,
                        (my_t <= mate).float(), my_pt[:, 0] / 52.5, my_pt[:, 1] / 52.5], -1)


GOAL_GEOM = 6


def goal_geometry(x):
    """[n, GOAL_GEOM] own-goal geometry from the input (attack frame, own goal centre at (-52.5, 0)): direction and
    distance ball -> goal centre, my perpendicular offset from that line, how far along it I stand, my goal distance."""
    import torch
    me = x[:, 0:2] * 52.5
    ball = me + x[:, 4:6] * 52.5
    goal = torch.tensor([-52.5, 0.0], dtype=x.dtype, device=x.device)
    v = goal - ball
    L = v.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    u = v / L
    w = me - ball
    along = (w * u).sum(-1)
    perp = w[:, 0] * u[:, 1] - w[:, 1] * u[:, 0]
    return torch.stack([u[:, 0], u[:, 1], L[:, 0] / 52.5, perp / 10.0, along / L[:, 0], (me - goal).norm(dim=-1) / 20.0], -1)


def build(K, width, ball_path=False, prev=0, context=False, gk_geom=False, ent_enc=0):
    import torch
    import torch.nn as nn

    D = len(TARGET)

    class Move(nn.Module):
        def __init__(self):
            super().__init__()
            if ent_enc:   # one small MLP shared by the 22 spec entity rows (keeps slot order), instead of the raw 616 inputs
                self.ent = nn.Sequential(nn.Linear(ENT_W, 64), nn.GELU(), nn.Linear(64, ent_enc))
            self.net = nn.Sequential(nn.Linear(NUM_DIM - (ENT_N * ENT_W - ENT_N * ent_enc if ent_enc else 0) + TACTIC_HINT + 4 * prev + (CONTEXT if context else 0) + (BALL_PATH if ball_path else 0)
                                               + (GOAL_GEOM if gk_geom else 0), width), nn.GELU(), nn.LayerNorm(width),
                                     nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width),
                                     nn.Linear(width, width), nn.GELU(), nn.Linear(width, K * (1 + 2 * D)))

        def forward(self, x):
            xin = x
            if ent_enc:
                e = self.ent(x[:, ENT0:ENT0 + ENT_N * ENT_W].reshape(len(x), ENT_N, ENT_W)).flatten(1)
                xin = torch.cat([x[:, :ENT0], e, x[:, ENT0 + ENT_N * ENT_W:]], -1)
            parts = [xin] + ([ball_path_features(x)] if ball_path else []) + ([goal_geometry(x)] if gk_geom else [])
            x = torch.cat(parts, -1) if len(parts) > 1 else x
            o = self.net(x).view(-1, K, 1 + 2 * D)
            return o[..., 0], torch.tanh(o[..., 1:1 + D]) * 1.05, o[..., 1 + D:].clamp(-5.0, 1.0)

    return Move()


def evaluate(model, x, y, near, dev):
    import torch
    model.eval()
    nll, err = [], []
    dims = torch.ones(1, len(TARGET), dtype=torch.bool, device=dev)
    with torch.no_grad():
        for s in range(0, len(x), 65536):
            xb, yb = x[s:s + 65536], y[s:s + 65536]
            logit, mu, ls = model(xb)
            nll.append(mdn_nll(logit, mu, ls, yb, dims).cpu())
            err.append((mu[torch.arange(len(xb)), logit.argmax(-1)] - yb).abs().cpu())
    nll, err, near = torch.cat(nll), torch.cat(err), near.cpu()
    group = lambda m: {"rows": int(m.sum()), "nll": float(nll[m].mean()),
                       "mode_mae": {CONTROLS[k]: round(float(err[m][:, i].mean()), 4) for i, k in enumerate(TARGET)}}
    return {"near": group(near), "far": group(~near)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default="Running_Labs/clm_mdn_10hz/traces")
    ap.add_argument("--output", default="Running_Labs/clm_mdn_10hz/move")
    ap.add_argument("--frames_every", type=int, default=5)
    ap.add_argument("--per_frame", type=int, default=6)
    ap.add_argument("--near_weight", type=float, default=5.0)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prev", type=int, default=0, help="own previous H frames of move controls as input")
    ap.add_argument("--prev_drop", type=float, default=0.4, help="training: zero the previous-action input of this share of rows")
    ap.add_argument("--prev_noise", type=float, default=0.05, help="training: Gaussian noise on the previous-action input")
    ap.add_argument("--context", action="store_true", help="add possession / carrier / restart / ball-rank context")
    ap.add_argument("--gk_geom", action="store_true", help="add own-goal geometry features (computed in the model)")
    ap.add_argument("--gk_weight", type=float, default=1.0, help="loss weight of goalkeeper (roster slot 0) rows")
    ap.add_argument("--press_weight", type=float, default=1.0,
                    help="with --context: loss weight of rows where the opponent has the ball and I am my team's nearest")
    ap.add_argument("--self_prev", default="", help="MOVE model (no --prev) whose own draws replace the previous-action "
                    "input on --self_prob of the training rows, like closed-loop feedback")
    ap.add_argument("--self_prob", type=float, default=0.5)
    ap.add_argument("--ent_enc", type=int, default=0, help="per-entity shared encoder output width (0 = raw entity inputs)")
    ap.add_argument("--spec_drop", type=float, default=0.0, help="training: zero the whole spec block of this share of rows")
    ap.add_argument("--zero_cols", default="", help="diagnostic: comma list of a:b input column ranges set to 0")
    ap.add_argument("--ball_path", action="store_true", help="add ball-path / reach-time features (computed in the model)")
    ap.add_argument("--extra_traces", default="", help="comma list of DAgger trace dirs (closed_loop --dagger_out), all "
                    "files added to the training split")
    ap.add_argument("--extra_weight", type=float, default=1.0, help="loss weight multiplier of --extra_traces rows")
    ap.add_argument("--loose_weight", type=float, default=1.0,
                    help="with --context: loss weight of rows where nobody has the ball (live) and I am < 20 m from it")
    a = ap.parse_args()

    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    sampler = None
    if a.self_prev:
        sk = torch.load(Path(a.self_prev) / "best.pt", map_location=dev, weights_only=False)
        sm = build(sk["cfg"]["K"], sk["cfg"]["width"], ball_path=sk["cfg"].get("ball_path", False)).to(dev).eval()
        sm.load_state_dict(sk["model"])
        gen = torch.Generator(device=dev).manual_seed(a.seed + 1)

        def sampler(xk):
            out = []
            with torch.no_grad():
                for s0 in range(0, len(xk), 65536):
                    logit, mu, ls = sm(torch.as_tensor(xk[s0:s0 + 65536], device=dev))
                    r = torch.arange(len(mu), device=dev)
                    kk = torch.multinomial(torch.softmax(logit, -1), 1, generator=gen)[:, 0]
                    yy = mu[r, kk] + ls[r, kk].exp() * torch.randn(mu[r, kk].shape, device=dev, generator=gen)
                    out.append(yy.clamp(-1, 1).cpu().numpy())
            return np.concatenate(out)
    own_t = None
    for s in ("train", "validation", "test"):
        got = load_split(a.traces, s, a.frames_every, a.per_frame, a.seed, a.prev, sampler if s == "train" else None,
                         a.context)
        x, y, near = got[:3]
        n_base = len(x)
        if s == "train" and a.extra_traces:
            for dd in filter(None, a.extra_traces.split(",")):
                ex = load_split(dd, "all", a.frames_every, a.per_frame, a.seed, a.prev, None, a.context)
                x, y, near = np.concatenate([x, ex[0]]), np.concatenate([y, ex[1]]), np.concatenate([near, ex[2]])
                print("extra", dd, "rows", len(ex[0]), flush=True)
            extra_mask = np.arange(len(x)) >= n_base
        for rg in filter(None, a.zero_cols.split(",")):
            lo, hi = map(int, rg.split(":")); x[:, lo:hi] = 0.0
        if s == "train" and sampler is not None:
            own_t = torch.as_tensor(got[3], device=dev)
        data[s] = (torch.as_tensor(x, device=dev), torch.as_tensor(y, device=dev), torch.as_tensor(near, device=dev))
        print(s, "rows", len(x), "near", int(near.sum()), flush=True)
    model = build(a.K, a.width, ball_path=a.ball_path, prev=a.prev, context=a.context, gk_geom=a.gk_geom,
                  ent_enc=a.ent_enc).to(dev)
    P0 = NUM_DIM + TACTIC_HINT
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    x, y, near = data["train"]
    steps = a.epochs * ((len(x) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    dims = torch.ones(1, len(TARGET), dtype=torch.bool, device=dev)
    weight = 1 + (a.near_weight - 1) * near.float()
    if a.gk_weight != 1.0:
        weight = weight * (1 + (a.gk_weight - 1) * (x[:, IS_GK] > 0.5).float())
    if a.extra_traces and a.extra_weight != 1.0:
        weight = weight * (1 + (a.extra_weight - 1) * torch.as_tensor(extra_mask, device=dev).float())
    if a.context and a.loose_weight != 1.0:
        C0 = NUM_DIM + TACTIC_HINT + 4 * a.prev
        loose = (x[:, C0 + 10:C0 + 14].abs().sum(-1) == 0) & (x[:, C0 + 15] < 0.5) & (x[:, C0 + 20] * 52.5 < 20)
        weight = weight * (1 + (a.loose_weight - 1) * loose.float())
        print("loose-near rows", int(loose.sum()), flush=True)
    if a.context and a.press_weight != 1.0:
        C0 = NUM_DIM + TACTIC_HINT + 4 * a.prev
        press = (x[:, C0 + 14] > 0.5) & (x[:, C0 + 17] > 0.5)   # possessor is an opponent & I am nearest
        weight = weight * (1 + (a.press_weight - 1) * press.float())
        print("press rows", int(press.sum()), flush=True)
    best, history = float("inf"), []
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(len(x), device=dev)
        total = 0.0
        for s in range(0, len(x), a.batch):
            i = perm[s:s + a.batch]
            xi = x[i]
            if a.prev:   # against copying the previous action: drop it for some rows, blur it for the rest
                xi = xi.clone()
                if own_t is not None:
                    use = torch.rand(len(xi), 1, device=dev) < a.self_prob
                    xi[:, P0:P0 + 4 * a.prev] = torch.where(use, own_t[i], xi[:, P0:P0 + 4 * a.prev])
                pa = xi[:, P0:P0 + 4 * a.prev]
                keep = (torch.rand(len(xi), 1, device=dev) >= a.prev_drop).float()
                xi[:, P0:P0 + 4 * a.prev] = (pa + a.prev_noise * torch.randn_like(pa)) * keep
            if a.spec_drop > 0:
                xi = xi.clone()
                drop = (torch.rand(len(xi), 1, device=dev) < a.spec_drop).float()
                xi[:, GEOM_DIM:NUM_DIM] = xi[:, GEOM_DIM:NUM_DIM] * (1 - drop)
            nll = mdn_nll(*model(xi), y[i], dims)
            loss = (nll * weight[i]).sum() / weight[i].sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += float(nll.sum())
        val = evaluate(model, *data["validation"], dev)
        score = val["near"]["nll"] + val["far"]["nll"]
        rec = {"epoch": epoch, "train_nll": total / len(x), "val": val}
        history.append(rec)
        print(json.dumps({"epoch": epoch, "train_nll": round(rec["train_nll"], 4), "val_near": round(val["near"]["nll"], 4),
                          "val_far": round(val["far"]["nll"], 4)}), flush=True)
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": vars(a)}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev)["model"])
    test = evaluate(model, *data["test"], dev)
    (out / "result.json").write_text(json.dumps({"test": test, "history": history}, indent=2))
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
