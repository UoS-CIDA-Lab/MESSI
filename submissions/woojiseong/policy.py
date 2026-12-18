"""MESSI league entry: distilled student of the CLM + MDN + MAPPO policy, rule goalkeeper.

Per decision (10 Hz) for the own eleven slots:
  1. features: marl/league_features.py rebuilds the training input from the league inputs only (own 11 SI rows,
     SI roster, SI tactics from on_tactics), own team presented first in its own attack frame;
  2. student (marl/student.py, student.pt): intent logits (masked by MESSI's intent availability hint), MOVE mode,
     per-intent kick mixtures and a pass-receiver head; intents are sampled only for players the hint allows to
     play the ball, everyone else moves; passes are aimed at the receiver head's teammate;
  3. goalkeeper: the built-in rule policy (footballworld.submission.RulePolicy) plays the own goalkeeper slot(s).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TEAM = 11
PLAN = "juego_de_posicion"     # own tactical-plan input (training used the rule plans; this one did best)
MOVE_STD = 0.05                # Gaussian noise on the MOVE mode, as in evaluation during training


class Policy:
    def __init__(self, directory: str) -> None:
        if directory not in sys.path:
            sys.path.insert(0, directory)
        import torch
        from footballworld.submission import RulePolicy
        from marl.league_features import LeagueFeatures
        from marl.student import build

        self.torch = torch
        torch.set_num_threads(1)   # tiny per-team network: thread start-up costs far more than the math
        ck = torch.load(Path(directory) / "student.pt", map_location="cpu", weights_only=False)
        self.model = build(**ck["cfg"]).eval()
        self.model.load_state_dict(ck["model"])
        self.kdims, self.kconst = ck["kdims"].bool(), ck["kconst"].float()
        self.move_std = ck["move_logstd"].float().exp() if "move_logstd" in ck else MOVE_STD
        self.receiver_sampling = ck.get("receiver_sampling", False)
        self.gen = torch.Generator().manual_seed(0)
        self.feats = LeagueFeatures(plan=PLAN)
        self.rule = RulePolicy()
        self.team = 0

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self.team = int(team)
        self.feats.reset(team, observation, roster)
        self.rule.reset(team, observation, roster)

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        self.feats.set_tactics(tactics)
        self.rule.on_tactics(tactics, roster)

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        self.rule.on_roster_change(observation, previous_roster, roster)

    def act(self, observation: dict, roster: dict) -> dict:
        torch = self.torch
        rule = self.rule.act(observation, roster)            # keeps the rule state in step; used for the goalkeeper
        f = self.feats.step(observation, roster)
        self._last = f
        hint = np.asarray(f["hint"], bool)
        valid = np.asarray(f["valid"], bool)
        with torch.no_grad():
            x = torch.as_tensor(f["x"])
            logits, mv, (kl, km, ks), rec = self.model(x)
            allow = torch.as_tensor(hint).clone()
            allow[:, 0] = True
            prob = torch.softmax(logits.masked_fill(~allow, -1e9), -1)
            sampled = torch.multinomial(prob, 1, generator=self.gen)[:, 0]
            ball = torch.as_tensor(hint[:, 1:].any(-1))        # players who may play the ball choose an intent
            intent = torch.where(ball, sampled, torch.zeros_like(sampled))
            act = torch.zeros(TEAM, 7)
            act[:, 4] = -1.0
            act[:, :4] = mv + self.move_std * torch.randn(mv.shape, generator=self.gen)
            k = (intent != 0).nonzero()[:, 0]
            if len(k):
                c = intent[k] - 1
                lg, mu, ls = kl[k, c], km[k, c], ks[k, c]
                kk = torch.multinomial(torch.softmax(lg, -1), 1, generator=self.gen)[:, 0]
                r = torch.arange(len(k))
                y = mu[r, kk] + ls[r, kk].exp() * torch.randn(mu[r, kk].shape, generator=self.gen)
                act[k] = torch.where(self.kdims[intent[k]], y, self.kconst[intent[k]])
            act = act.clamp(-1, 1)
            ctrl = act.numpy().astype(np.float32)
            it = intent.numpy().astype(np.int64)
            p = np.flatnonzero(it == 2)
            if len(p) and self.receiver_sampling:
                from marl.student_rl import receiver_mask, snap_receiver
                receiver = torch.full_like(intent, 11)
                rows = torch.as_tensor(p)
                probabilities = torch.softmax(rec[rows].masked_fill(~receiver_mask(x[rows]), -1e9), -1)
                receiver[rows] = torch.multinomial(probabilities, 1, generator=self.gen)[:, 0]
                ctrl = snap_receiver(act, intent, receiver, x).numpy().astype(np.float32)
            elif len(p):                                        # aim passes at the receiver head's teammate
                from marl.kick_mdn import mate_dirs
                u, on = mate_dirs(f["kick_x"][p])
                pr = torch.softmax(rec[torch.as_tensor(p)], -1)[:, :TEAM].numpy() * on
                kk = pr.argmax(1)
                ok = pr.max(1) > 0
                mag = np.linalg.norm(ctrl[p, 2:4], axis=-1)
                ctrl[p[ok], 2:4] = u[ok, kk[ok]] * mag[ok, None]
        it[~valid] = 0
        ctrl[~valid] = 0.0
        gk = np.asarray(roster["is_goalkeeper"], bool)[self.team * TEAM:self.team * TEAM + TEAM]
        out = {"intent": it, "move": ctrl[:, 0:2], "force_to_ball": ctrl[:, 2:4], "launch": ctrl[:, 4],
               "spin": ctrl[:, 5:7]}
        if gk.any():
            for key in out:
                out[key] = np.array(out[key], copy=True)
                out[key][gk] = np.asarray(rule[key])[gk]
        self.feats.record_intents(out["intent"])
        out["intent"] = out["intent"].astype(np.int32)
        for key in ("move", "force_to_ball", "launch", "spin"):
            out[key] = np.asarray(out[key], np.float32)
        return out
