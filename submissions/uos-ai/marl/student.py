#!/usr/bin/env python3
"""Small student policy distilled from the CLM + MDN + MAPPO teacher, for a CPU league budget
(entry <= 16 MB, <= 20 M FLOPs per decision of 11 players, <= 64 MB working memory, <= 256 KB policy state).

One network per outfield player (shared weights), no language model:
  input  x [929] = move_x (numeric_features 869 | own plan 5 | hint 6 | move_context 21) + history_features 28
  in-model features: per-entity encoder of the 22 spec entities (28 -> 32 -> 8), ball path (12), pass lanes (33)
  trunk  MLP 384 -> 256 -> 256
  heads  intent logits (6, hint-masked) | MOVE mode (4) | kick MDN per intent (5 x K x (1 + 2 x 7)) | receiver (12)

Teacher labels (distill_labels): intent probabilities recorded in closed loop (closed_loop --distill_out); MOVE mode,
kick mixtures and receiver logits recomputed offline from the same inputs with the teacher's RL nets.

  Base/CLM/.venv/bin/python -m Tools.marl_rl.student train --data a.npz,b.npz --teacher ckpt.pt --output DIR
  Base/CLM/.venv/bin/python -m Tools.marl_rl.student flops --model DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .clm_mdn import FEAT_DIM, IS_GK, NUM_DIM, mdn_nll
from .move_model import BALL_PATH, CONTEXT, ENT0, ENT_N, ENT_W, TACTIC_HINT, ball_path_features

MX = NUM_DIM + TACTIC_HINT + CONTEXT        # 901 move_x
HX = FEAT_DIM - NUM_DIM                     # 28 history features
X = MX + HX                                 # 929 student input
HINT0 = NUM_DIM + 5                         # hint inside move_x
D7 = 7


def kick_x_of(x):
    """[n, 903] the teacher's kick input (features = numeric + history, then hint) from the student input."""
    import torch
    return torch.cat([x[:, :NUM_DIM], x[:, MX:MX + HX], x[:, HINT0:HINT0 + 6]], -1)


def build(K=4, enc=8, w1=384, w2=256):
    import torch
    import torch.nn as nn
    from .kick_mdn import LANE, lane_features

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.K, self.cfg = K, dict(K=K, enc=enc, w1=w1, w2=w2)
            self.ent = nn.Sequential(nn.Linear(ENT_W, 32), nn.GELU(), nn.Linear(32, enc))
            din = X - ENT_N * ENT_W + ENT_N * enc + BALL_PATH + LANE
            self.trunk = nn.Sequential(nn.Linear(din, w1), nn.GELU(), nn.LayerNorm(w1), nn.Linear(w1, w2), nn.GELU(),
                                       nn.LayerNorm(w2), nn.Linear(w2, w2), nn.GELU())
            self.intent = nn.Linear(w2, 6)
            self.move = nn.Linear(w2, 4)
            self.kick = nn.Linear(w2, 5 * K * (1 + 2 * D7))
            self.receiver = nn.Linear(w2, 12)

        def forward(self, x):
            n = len(x)
            e = self.ent(x[:, ENT0:ENT0 + ENT_N * ENT_W].reshape(n, ENT_N, ENT_W)).flatten(1)
            parts = [x[:, :ENT0], e, x[:, ENT0 + ENT_N * ENT_W:], ball_path_features(x[:, :MX]), lane_features(kick_x_of(x))]
            h = self.trunk(torch.cat(parts, -1))
            k = self.kick(h).view(n, 5, K, 1 + 2 * D7)
            kick = (k[..., 0], torch.tanh(k[..., 1:1 + D7]) * 1.05, k[..., 1 + D7:].clamp(-6.0, 1.0))   # [n, 5, K, .]
            return self.intent(h), torch.tanh(self.move(h)) * 1.05, kick, self.receiver(h)

    return Student()


# ------------------------------------------------------------------ teacher labels
def teacher_nets(teacher, move_dir, kick_dir, dev):
    import torch
    from . import kick_mdn, move_model
    ck = torch.load(teacher, map_location="cpu", weights_only=False)
    mc = torch.load(Path(move_dir) / "best.pt", map_location="cpu", weights_only=False)["cfg"]
    kk = torch.load(Path(kick_dir) / "best.pt", map_location="cpu", weights_only=False)
    kc = kk["cfg"]
    move = move_model.build(mc["K"], mc["width"], ball_path=mc["ball_path"], prev=mc["prev"], context=mc["context"],
                            gk_geom=mc["gk_geom"], ent_enc=mc["ent_enc"]).to(dev).eval()
    move.load_state_dict(ck["move"])
    kick = kick_mdn.build(kc["K"], kc["width"], aux=kc.get("aux_receiver", 0) > 0, lane=kc.get("lane", False),
                          D=kk["dims"].shape[1], gk_head=kc.get("gk_head", False), ball_path=kc.get("ball_path", False)).to(dev).eval()
    kick.load_state_dict(ck["kick"])
    return move, kick, torch.as_tensor(kk["dims"], device=dev), torch.as_tensor(kk["const"], device=dev)


def distill_labels(x, hint, move, kick, dev, batch=32768):
    """Teacher MOVE mode [n, 4]; per kick intent mixture (logit [n,5,Kt], mu [n,5,Kt,7], log sigma) and receiver
    logits [n, 12] (for intent PASS) on the rows whose hint allows that intent (other rows are unused)."""
    import torch
    outs = {"move": [], "kl": [], "km": [], "ks": [], "rec": []}
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.as_tensor(x[s:s + batch], device=dev, dtype=torch.float32)
            lo, mu, _ = move(xb[:, :MX])
            outs["move"].append(mu[torch.arange(len(xb)), lo.argmax(-1)].cpu())
            kx = kick_x_of(xb)
            L, M, S = [], [], []
            for c in range(1, 6):
                it = torch.full((len(xb),), c, dtype=torch.long, device=dev)
                o = kick(kx, it, with_aux=(c == 2))
                L.append(o[0]); M.append(o[1]); S.append(o[2])
                if c == 2:
                    outs["rec"].append(o[3].cpu())
            outs["kl"].append(torch.stack(L, 1).cpu()); outs["km"].append(torch.stack(M, 1).cpu()); outs["ks"].append(torch.stack(S, 1).cpu())
    return {k: torch.cat(v) for k, v in outs.items()}


def load_data(paths):
    parts = [np.load(p) for p in paths]
    cat = lambda k: np.concatenate([d[k] for d in parts])
    return cat("x"), cat("hint"), cat("prob"), cat("clm")


# ------------------------------------------------------------------ training
def train(a):
    import torch
    dev = "cuda"
    torch.manual_seed(a.seed)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    x, hint, prob, clm = load_data(a.data.split(","))
    keep = ~(x[:, IS_GK].astype(np.float32) > 0.5)          # goalkeepers stay rule-based
    x, hint, prob, clm = x[keep], hint[keep], prob[keep], clm[keep]
    print(json.dumps({"rows": len(x), "clm_rows": int(clm.sum())}), flush=True)
    move_t, kick_t, kdims, kconst = teacher_nets(a.teacher, a.move, a.kick, dev)
    lab = distill_labels(x, hint, move_t, kick_t, dev)
    n = len(x)
    perm = np.random.default_rng(a.seed).permutation(n)
    val = perm[: n // 20]; tr = perm[n // 20:]
    X_ = torch.as_tensor(x, device=dev)
    H_ = torch.as_tensor(hint, device=dev); P_ = torch.as_tensor(prob, device=dev); C_ = torch.as_tensor(clm, device=dev)
    lab = {k: v.to(dev) for k, v in lab.items()}
    model = build(a.K, a.enc, a.w1, a.w2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    kd = kdims[1:6]                                          # [5, 7] used controls per kick intent

    def losses(i, sample=True):
        xb = X_[i].float()
        logits, mv, (kl, km, ks), rec = model(xb)
        allow = H_[i].clone(); allow[:, 0] = True
        c = C_[i]
        lp = torch.log_softmax(logits.masked_fill(~allow, -1e9), -1)
        l_int = -(P_[i] * torch.where(allow, lp, torch.zeros_like(lp))).sum(-1)
        l_int = (l_int * c).sum() / c.sum().clamp_min(1)
        l_move = ((mv - lab["move"][i]) ** 2).sum(-1).mean()
        # kick: student mixture NLL of draws from the teacher mixture, for every hint-allowed kick intent
        tl, tm, ts = lab["kl"][i], lab["km"][i], lab["ks"][i]              # [b, 5, Kt, 7]
        b = len(i)
        kk = torch.distributions.Categorical(logits=tl).sample()           # [b, 5]
        ar = torch.arange(b, device=dev)[:, None]; c5 = torch.arange(5, device=dev)[None]
        y = tm[ar, c5, kk] + ts[ar, c5, kk].exp() * torch.randn_like(tm[:, :, 0])   # [b, 5, 7]
        z = (y[:, :, None] - km) / ks.exp()                                 # [b, 5, K, 7]
        comp = ((-0.5 * z ** 2 - ks - 0.9189385) * kd[None, :, None]).sum(-1)
        nll = -torch.logsumexp(torch.log_softmax(kl, -1) + comp, -1)        # [b, 5]
        w = allow[:, 1:].float() * c[:, None].float()
        l_kick = (nll * w).sum() / w.sum().clamp_min(1)
        pw = allow[:, 2].float() * c.float()
        l_rec = (-(torch.softmax(lab["rec"][i], -1) * torch.log_softmax(rec, -1)).sum(-1) * pw).sum() / pw.sum().clamp_min(1)
        return l_int, l_move, l_kick, l_rec

    best, hist = float("inf"), []
    for ep in range(a.epochs):
        model.train()
        rp = torch.as_tensor(np.random.default_rng([a.seed, ep]).permutation(tr), device=dev)
        tot = np.zeros(4)
        for s in range(0, len(rp), a.batch):
            i = rp[s:s + a.batch]
            li, lm, lk, lr_ = losses(i)
            loss = li + a.w_move * lm + a.w_kick * lk + a.w_rec * lr_
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += [li.item(), lm.item(), lk.item(), lr_.item()]
        model.eval()
        with torch.no_grad():
            vi = torch.as_tensor(val, device=dev)
            v = np.mean([[t.item() for t in losses(vi[s:s + 16384])] for s in range(0, len(vi), 16384)], 0)
            # intent agreement with the teacher's most likely intent on CLM rows
            vc = vi[C_[vi]]
            lg = model(X_[vc].float())[0]
            al = H_[vc].clone(); al[:, 0] = True
            agree = float((lg.masked_fill(~al, -1e9).argmax(-1) == P_[vc].argmax(-1)).float().mean())
        rec = {"epoch": ep, "train": (tot / max(1, len(rp) // a.batch)).round(4).tolist(), "val": np.round(v, 4).tolist(),
               "val_intent_agree": round(agree, 4)}
        hist.append(rec); print(json.dumps(rec), flush=True)
        score = v[0] + a.w_move * v[1] + a.w_kick * v[2] + a.w_rec * v[3]
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": model.cfg, "kdims": kdims.cpu(), "kconst": kconst.cpu(),
                        "args": vars(a)}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(hist, indent=1))


# ------------------------------------------------------------------ closed-loop policy (closed_loop --student DIR)
class StudentPolicy:
    def __init__(self, a):
        import torch
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(Path(a.student) / "best.pt", map_location="cpu", weights_only=False)
        self.model = build(**ck["cfg"]).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.kdims, self.kconst = ck["kdims"].to(self.dev), ck["kconst"].to(self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(a.seed)
        self.pass_snap = a.pass_snap
        self.move_std = a.student_move_std

    def decide(self, req):
        torch = self.torch
        n, m = len(req["move_x"]), len(req["only_x"])
        xs = []
        if n:
            xs.append(np.concatenate([req["move_x"], req["kick_x"][:, NUM_DIM:FEAT_DIM]], -1))
        if m:
            xs.append(np.concatenate([req["only_x"], req["only_hist"]], -1))
        if not xs:
            return {"intent": np.zeros(0, np.int64), "prob": np.zeros((0, 6), np.float32), "ctrl": np.zeros((0, 7), np.float32)}
        x = torch.as_tensor(np.concatenate(xs).astype(np.float32), device=self.dev)
        with torch.no_grad():
            logits, mv, (kl, km, ks), rec = self.model(x)
            allow = torch.zeros(n + m, 6, dtype=torch.bool, device=self.dev); allow[:, 0] = True
            if n:
                allow[:n] = torch.as_tensor(req["hints"], device=self.dev); allow[:, 0] = True
            prob = torch.softmax(logits.masked_fill(~allow, -1e9), -1)
            intent = torch.zeros(n + m, dtype=torch.long, device=self.dev)
            if n:
                intent[:n] = torch.multinomial(prob[:n], 1, generator=self.gen)[:, 0]
            act = torch.zeros(n + m, 7, device=self.dev); act[:, 4] = -1.0
            mvn = mv + self.move_std * torch.randn(mv.shape, device=self.dev, generator=self.gen)
            act[:, :4] = mvn
            k = (intent != 0).nonzero()[:, 0]
            if len(k):
                c = intent[k] - 1
                lg, mu, ls = kl[k, c], km[k, c], ks[k, c]
                kk = torch.multinomial(torch.softmax(lg, -1), 1, generator=self.gen)[:, 0]
                r = torch.arange(len(k), device=self.dev)
                y = mu[r, kk] + ls[r, kk].exp() * torch.randn(mu[r, kk].shape, device=self.dev, generator=self.gen)
                act[k] = torch.where(self.kdims[intent[k]], y, self.kconst[intent[k]])
            act = act.clamp(-1, 1)
        ctrl = act.cpu().numpy()
        it = intent.cpu().numpy()
        p = np.flatnonzero(it[:n] == 2)
        if self.pass_snap == "receiver" and len(p):
            from .kick_mdn import mate_dirs
            u, on = mate_dirs(req["kick_x"][p])
            pr = torch.softmax(rec[torch.as_tensor(p, device=self.dev)], -1)[:, :11].cpu().numpy() * on
            kk = pr.argmax(1); ok = pr.max(1) > 0
            mag = np.linalg.norm(ctrl[p, 2:4], axis=-1)
            ctrl[p[ok], 2:4] = u[ok, kk[ok]] * mag[ok, None]
        return {"intent": it[:n], "prob": prob[:n].cpu().numpy(), "ctrl": ctrl}


# ------------------------------------------------------------------ budget
def flops(a):
    """Multiply-adds x 2 of every Linear layer for one player (all heads), times 11; parameter bytes."""
    import torch
    ck = torch.load(Path(a.model) / "best.pt", map_location="cpu", weights_only=False)
    model = build(**ck["cfg"])
    model.load_state_dict(ck["model"])
    macs = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            per = mod.in_features * mod.out_features
            macs += per * (ENT_N if name.startswith("ent.") else 1)
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"linear_flops_per_player": 2 * macs, "linear_flops_11_players": 22 * macs, "params": params,
                      "fp32_MB": round(params * 4 / 2 ** 20, 2), "fp16_MB": round(params * 2 / 2 ** 20, 2)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--teacher", required=True)
    t.add_argument("--move", default="Running_Labs/clm_mdn_10hz/move_dagger3")
    t.add_argument("--kick", default="Running_Labs/clm_mdn_10hz/kick_dagger3")
    t.add_argument("--output", required=True)
    t.add_argument("--K", type=int, default=4); t.add_argument("--enc", type=int, default=8)
    t.add_argument("--w1", type=int, default=384); t.add_argument("--w2", type=int, default=256)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=1e-3); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--w_move", type=float, default=20.0); t.add_argument("--w_kick", type=float, default=0.1)
    t.add_argument("--w_rec", type=float, default=0.5)
    f = sub.add_parser("flops"); f.add_argument("--model", required=True)
    a = ap.parse_args()
    {"train": train, "flops": flops}[a.cmd](a)


if __name__ == "__main__":
    main()
