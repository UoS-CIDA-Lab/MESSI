#!/usr/bin/env python3
"""Continuous controls of the ball intents (CONTROL, PASS, SHOT, CLEAR, CHALLENGE) from exact simulator numbers.

The language model picks the intent; this MDN gives the 7 controls for it: a mixture of K diagonal Gaussians per
intent over the controls that intent actually uses (the others are the rule's constants, taken from training data).
Inputs: clm_mdn.features (131 exact numbers + 31 time / history) and the hint. No language model, no CLM softmax.

  CUDA_VISIBLE_DEVICES=1 Base/CLM/.venv/bin/python -m Tools.marl_rl.kick_mdn --output Running_Labs/clm_mdn_10hz/kick_mdn
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .clm_mdn import CONTROLS, FEAT_DIM, INTENTS, IS_GK, features, mdn_nll, split_of
from .spec_obs import load_trace
from .move_model import BALL_PATH, ball_path_features

FEAT = FEAT_DIM + 6
NO_RECEIVER = 11
MAG_SCALE = 1.5                    # polar: |force| / MAG_SCALE stays inside the tanh range of the means


def encode_polar(y):
    """[n, 7] controls -> [n, 8]: move(2), unit force direction(2), launch, spin(2), |force| / MAG_SCALE.
    Direction and strength get separate Gaussians, so an uncertain direction no longer shrinks the kick."""
    f = y[:, 2:4]
    mag = np.linalg.norm(f, axis=-1, keepdims=True)
    u = np.where(mag > 1e-6, f / np.maximum(mag, 1e-6), 0.0)
    return np.concatenate([y[:, :2], u, y[:, 4:7], mag / MAG_SCALE], -1).astype(np.float32)


def decode_polar(v):
    """[..., 8] (torch) -> [..., 7] controls: force = |force| * unit(direction)."""
    import torch
    u = v[..., 2:4]
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    f = u * (v[..., 7:8] * MAG_SCALE).clamp_min(0.0)
    return torch.cat([v[..., :2], f, v[..., 4:7]], -1)


def rows_of(path, rs_dir=None):
    t = load_trace(path, ("hint", "intent", "action", "plans", "rule_intent", "rs_planned_receiver"))
    lab = t.get("rule_intent", t["intent"])   # DAgger traces: intent = played (history features), rule_intent = label
    f, j = np.nonzero((lab >= 1) & t["on_pitch"])
    x = np.concatenate([features(t, f, j), t["hint"][f, j].astype(np.float32)], -1)
    # Planned receiver from the rule memory (traces_rs, same match): own-team roster slot, -1 when not recorded.
    recv = np.full(len(f), -1, np.int64)
    rs = Path(rs_dir) / Path(path).name if rs_dir else None
    if rs_dir and "rs_planned_receiver" in t:   # DAgger traces carry the rule memory themselves
        pr = t["rs_planned_receiver"][f, j]
        ok = (pr >= 0) & (pr < 22) & (pr // 11 == j // 11) & (pr != j)
        recv = np.where(ok, pr % 11, NO_RECEIVER).astype(np.int64)
    elif rs is not None and rs.exists():
        with np.load(rs) as z:
            pr = z["rs_planned_receiver"][f, j]
        ok = (pr >= 0) & (pr < 22) & (pr // 11 == j // 11) & (pr != j)
        recv = np.where(ok, pr % 11, NO_RECEIVER).astype(np.int64)
    return x, t["action"][f, j].astype(np.float32), lab[f, j].astype(np.int64), recv


def load_split(traces, split, rs_dir=None):
    """split "all" = every file of the directory (DAgger traces)."""
    parts = [rows_of(p, rs_dir) for p in sorted(Path(traces).glob("*.npz")) if split == "all" or split_of(p.stem) == split]
    return [np.concatenate(c) for c in zip(*parts)]


def mate_dirs(x):
    """[n, 11, 2] unit directions from the player to each own-team roster slot (attack frame) and [n, 11] validity."""
    rel = x[:, 10:120].reshape(len(x), 22, 5)[:, :11]
    on = rel[..., 4] > 0.5
    v = rel[..., :2]
    n = np.linalg.norm(v, axis=-1)
    on &= n > 1e-6
    # the player himself sits at relative position 0 and is dropped by the norm test above
    return v / np.maximum(n, 1e-6)[..., None], on


def snap_pass(force, x, max_deg):
    """Rotate each pass force onto the nearest teammate direction when it is within max_deg (magnitude kept)."""
    u, on = mate_dirs(x)
    mag = np.linalg.norm(force, axis=-1)
    a = np.arctan2(force[:, 1], force[:, 0])[:, None]
    b = np.arctan2(u[..., 1], u[..., 0])
    d = np.abs((b - a + np.pi) % (2 * np.pi) - np.pi)
    d[~on] = np.inf
    k = d.argmin(1)
    hit = d[np.arange(len(x)), k] <= np.radians(max_deg)
    out = force.copy()
    out[hit] = u[np.arange(len(x)), k][hit] * mag[hit, None]
    return out


LANE = 33


def lane_features(x, pressure_cap=None):
    """Pass-lane geometry per own-team roster slot, computed from the relative positions already in the input:
    closest opponent to the passer->teammate segment, opponents within 3 m of it, closest opponent to the teammate.
    pressure_cap: optional positive count cap, normalized by that cap. None preserves the legacy count / 3."""
    import torch
    if pressure_cap is not None and (type(pressure_cap) is not int or pressure_cap <= 0):
        raise ValueError("pressure_cap must be a positive integer")
    n = len(x)
    rel = x[:, 10:120].view(n, 22, 5)
    pos, on = rel[..., :2] * 52.5, rel[..., 4] > 0.5
    mates, opp = pos[:, :11], pos[:, 11:]
    opp_on = on[:, 11:]
    m2 = (mates ** 2).sum(-1, keepdim=True).clamp_min(1e-6)                              # [n, 11, 1]
    t = ((opp[:, None] * mates[:, :, None]).sum(-1) / m2).clamp(0, 1)                    # [n, 11 mates, 11 opps]
    d_lane = (opp[:, None] - t[..., None] * mates[:, :, None]).norm(dim=-1)
    d_mark = (opp[:, None] - mates[:, :, None]).norm(dim=-1)
    big = torch.full_like(d_lane, 99.0)
    d_lane = torch.where(opp_on[:, None], d_lane, big)
    d_mark = torch.where(opp_on[:, None], d_mark, big)
    valid = (on[:, :11] & (m2[..., 0] > 1e-4)).float()
    count = (d_lane < 3).float().sum(-1)
    pressure = count / 3 if pressure_cap is None else count.clamp(max=pressure_cap) / pressure_cap
    f = torch.stack([d_lane.min(-1).values.clamp(max=30) / 10, pressure,
                     d_mark.min(-1).values.clamp(max=30) / 10], -1) * valid[..., None]
    return f.reshape(n, LANE)


Y_INDEX = [1, 3, 5, 8] + [10 + 5 * k + o for k in range(22) for o in (1, 3)]   # y components of features()


def mirror(x, y):
    """Left-right mirror of rows (attack frame y -> -y): input y components, move_y, force_y and side spin."""
    raise NotImplementedError("mirror predates the spec input layout (the spec block's y columns are not flipped)")
    x, y = x.copy(), y.copy()
    x[:, Y_INDEX] *= -1
    y[:, [1, 3, 5]] *= -1
    return x, y


def build(K, width, aux=False, lane=False, D=7, gk_head=False, ball_path=False):
    import torch
    import torch.nn as nn

    class Kick(nn.Module):
        def __init__(self):
            super().__init__()
            self.K = K
            self.lane = lane
            self.G = 2 if gk_head else 1     # separate mixture heads for the goalkeeper (roster slot 0)
            extra = (LANE if lane else 0) + (BALL_PATH if ball_path else 0)
            self.net = nn.Sequential(nn.Linear(FEAT + extra, width), nn.GELU(), nn.LayerNorm(width),
                                     nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width),
                                     nn.Linear(width, width), nn.GELU(), nn.Linear(width, self.G * 6 * K * (1 + 2 * D)))
            if aux:   # training-only head: the rule's planned receiver (12 = 11 roster slots + none)
                self.receiver = nn.Linear(width, 12)

        def forward(self, x, intent, with_aux=False):
            head = intent + 6 * (x[:, IS_GK] > 0.5).long() if self.G == 2 else intent
            parts = [x]
            if self.lane:
                parts.append(lane_features(x))
            if ball_path:
                parts.append(ball_path_features(x))
            x = torch.cat(parts, -1) if len(parts) > 1 else x
            h = self.net[:-1](x)
            o = self.net[-1](h).view(-1, self.G * 6, self.K, 1 + 2 * D)[torch.arange(len(x)), head]
            out = (o[..., 0], torch.tanh(o[..., 1:1 + D]) * 1.05, o[..., 1 + D:].clamp(-6.0, 1.0))
            return out + (self.receiver(h),) if with_aux else out

    return Kick()


def component_logp(mu, log_sigma, y, dims):
    z = (y[:, None] - mu) / log_sigma.exp()
    return ((-0.5 * z ** 2 - log_sigma - 0.9189385) * dims[:, None]).sum(-1)      # [n, K]


def sample(model, x, intent, dims, const, gen=None, mode=False):
    """[n, 7] controls: one draw of the intent's mixture on its used controls, the rule's constant elsewhere."""
    import torch
    logit, mu, ls = model(x, intent)
    if mode:
        k = logit.argmax(-1)
        y = mu[torch.arange(len(x)), k]
    else:
        k = torch.multinomial(torch.softmax(logit, -1), 1, generator=gen)[:, 0]
        m, s = mu[torch.arange(len(x)), k], ls[torch.arange(len(x)), k].exp()
        y = m + s * torch.randn(m.shape, device=m.device, generator=gen)
    d = dims[intent]
    y = torch.where(d, y, const[intent])
    return (decode_polar(y) if y.shape[-1] == 8 else y).clamp(-1.0, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default="Running_Labs/clm_mdn_10hz/traces")
    ap.add_argument("--output", default="Running_Labs/clm_mdn_10hz/kick_mdn")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--class_power", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wta_epochs", type=int, default=0,
                    help="first N epochs: relaxed winner-takes-all (best component gets 1-eps of the loss) against mixture collapse")
    ap.add_argument("--wta_eps", type=float, default=0.05)
    ap.add_argument("--usage_entropy", type=float, default=0.0,
                    help="bonus on the entropy of the batch-mean mixture weights per intent (component usage)")
    ap.add_argument("--aux_receiver", type=float, default=0.0, help="weight of the planned-receiver CE (traces_rs rows)")
    ap.add_argument("--lane", action="store_true", help="add pass-lane geometry per teammate (computed in the model)")
    ap.add_argument("--gk_head", action="store_true", help="separate mixture heads for the goalkeeper")
    ap.add_argument("--gk_weight", type=float, default=1.0, help="loss weight of goalkeeper rows")
    ap.add_argument("--gk_mirror", action="store_true", help="add left-right mirrored copies of the goalkeeper training rows")
    ap.add_argument("--ball_path", action="store_true", help="add the MOVE model's ball-path / reach features")
    ap.add_argument("--polar", action="store_true", help="force as unit direction + separate strength (8 targets)")
    ap.add_argument("--rs_traces", default="Running_Labs/clm_mdn_10hz/traces_rs")
    ap.add_argument("--extra_traces", default="", help="comma list of DAgger trace dirs (closed_loop --dagger_out), all "
                    "files added to the training split")
    a = ap.parse_args()

    import torch

    dev = "cuda"
    torch.manual_seed(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    raw = {}
    for s in ("train", "validation", "test"):
        x, y, it, rc = load_split(a.traces, s, a.rs_traces if a.aux_receiver > 0 else None)
        if s == "train" and a.extra_traces:
            for dd in filter(None, a.extra_traces.split(",")):
                ex = load_split(dd, "all", dd if a.aux_receiver > 0 else None)
                x, y, it, rc = (np.concatenate([u, v]) for u, v in zip((x, y, it, rc), ex))
                print("extra", dd, "rows", len(ex[0]), flush=True)
        if s == "train" and a.gk_mirror:
            g = x[:, IS_GK] > 0.5
            mx, my = mirror(x[g], y[g])
            x, y, it, rc = np.concatenate([x, mx]), np.concatenate([y, my]), np.concatenate([it, it[g]]), np.concatenate([rc, rc[g]])
            print("mirrored goalkeeper rows", int(g.sum()), flush=True)
        raw[s] = (x, y, it)
        if a.polar:
            y = encode_polar(y)
        data[s] = [torch.as_tensor(v, device=dev) for v in (x, y, it)]
        if s == "train":
            recv_t = torch.as_tensor(rc, device=dev)
        print(s, "rows", len(x), np.bincount(it, minlength=6).tolist(), "receiver rows", int((rc >= 0).sum()), flush=True)
    x, y, it = data["train"]
    yc = y.cpu().numpy(); ic = it.cpu().numpy()
    D = yc.shape[1]
    dims = np.zeros((6, D), bool)
    const = np.zeros((6, D), np.float32)
    for c in range(1, 6):
        v = yc[ic == c]
        dims[c] = v.std(0) > 1e-3
        const[c] = np.median(v, 0)
    dims_t, const_t = torch.as_tensor(dims, device=dev), torch.as_tensor(const, device=dev)
    r7 = raw["train"][1]
    used7 = np.stack([r7[ic == c].std(0) > 1e-3 if c else np.zeros(7, bool) for c in range(6)])
    freq = np.bincount(ic, minlength=6).astype(np.float64)
    w = torch.as_tensor(np.where(freq > 0, (freq.sum() / np.maximum(freq, 1)) ** a.class_power, 0.0), dtype=torch.float32,
                        device=dev)
    model = build(a.K, a.width, aux=a.aux_receiver > 0, lane=a.lane, D=D, gk_head=a.gk_head, ball_path=a.ball_path).to(dev)
    gkw = 1 + (a.gk_weight - 1) * (x[:, IS_GK] > 0.5).float()
    dec = decode_polar if a.polar else (lambda v: v)
    y7 = {s: torch.as_tensor(raw[s][1], device=dev) for s in raw}   # controls space, for the errors
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(x) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)

    def evaluate(x, y, it, y7):
        model.eval()
        res = {}
        with torch.no_grad():
            nll, err = [], []
            for s in range(0, len(x), 65536):
                xb, yb, ib = x[s:s + 65536], y[s:s + 65536], it[s:s + 65536]
                logit, mu, ls = model(xb, ib)
                nll.append(mdn_nll(logit, mu, ls, yb, dims_t[ib]))
                m = torch.where(dims_t[ib], mu[torch.arange(len(xb)), logit.argmax(-1)], const_t[ib])
                err.append((dec(m) - y7[s:s + 65536]).abs())
            nll, err = torch.cat(nll), torch.cat(err)
        for c in range(1, 6):
            m = it == c
            if m.any():
                res[INTENTS[c]] = {"rows": int(m.sum()), "nll": round(float(nll[m].mean()), 4),
                                   "mode_mae": {CONTROLS[k]: round(float(err[m][:, k].mean()), 4) for k in range(7) if used7[c, k]}}
        res["PASS"]["angle"] = pass_angles(x, y7, it)
        return res

    def pass_angles(x, y, it):
        """Pass force direction vs the rule: mode / sampled / best component, with and without snapping."""
        m = it == 2
        xp, yp = x[m][:20000], y[m][:20000]      # yp: controls space
        with torch.no_grad():
            logit, mu, ls = model(xp, torch.full((len(xp),), 2, device=dev))
        cst = const_t[2]
        gen = torch.Generator(device=dev).manual_seed(0)
        r = torch.arange(len(xp), device=dev)
        k = torch.multinomial(torch.softmax(logit, -1), 1, generator=gen)[:, 0]
        samp = mu[r, k] + ls[r, k].exp() * torch.randn(mu[r, k].shape, device=dev, generator=gen)
        samp = dec(torch.where(dims_t[2], samp, cst))
        mode_v = dec(torch.where(dims_t[2], mu[r, logit.argmax(-1)], cst))
        mu = dec(torch.where(dims_t[2], mu, cst))
        ang = lambda v: torch.atan2(v[..., 3], v[..., 2])
        err = lambda v: torch.rad2deg(((ang(v) - ang(yp) + torch.pi) % (2 * torch.pi) - torch.pi).abs())
        best = torch.rad2deg(((ang(mu) - ang(yp)[:, None] + torch.pi) % (2 * torch.pi) - torch.pi).abs()).min(-1).values
        xn, yn = xp.cpu().numpy(), yp.cpu().numpy()
        out = {"usage": torch.softmax(logit, -1).mean(0).round(decimals=3).tolist()}
        for name, v in (("mode", mode_v), ("sample", samp)):
            e = err(v).cpu().numpy()
            sn = snap_pass(v[:, 2:4].cpu().numpy(), xn, 20.0)
            es = np.degrees(np.abs((np.arctan2(sn[:, 1], sn[:, 0]) - np.arctan2(yn[:, 3], yn[:, 2]) + np.pi) % (2 * np.pi) - np.pi))
            out[name] = {"median_deg": round(float(np.median(e)), 1), "within_20": round(float((e < 20).mean()), 3),
                         "snap20_within_10": round(float((es < 10).mean()), 3), "snap20_within_20": round(float((es < 20).mean()), 3),
                         "force_norm": round(float(v[:, 2:4].norm(dim=-1).mean()), 3)}
        b = best.cpu().numpy()
        out["best_component"] = {"median_deg": round(float(np.median(b)), 1), "within_20": round(float((b < 20).mean()), 3)}
        out["rule_force_norm"] = round(float(np.linalg.norm(yn[:, 2:4], axis=-1).mean()), 3)
        return out

    best, hist = float("inf"), []
    for epoch in range(a.epochs):
        model.train()
        perm = torch.randperm(len(x), device=dev)
        for s in range(0, len(x), a.batch):
            i = perm[s:s + a.batch]
            pred = model(x[i], it[i], with_aux=a.aux_receiver > 0)
            logit, mu, ls = pred[:3]
            lp = component_logp(mu, ls, y[i], dims_t[it[i]])
            logw = torch.log_softmax(logit, -1)
            if epoch < a.wta_epochs:
                best_k = lp.detach().argmax(-1, keepdim=True)
                q = torch.full_like(lp, a.wta_eps / max(1, a.K - 1)).scatter(1, best_k, 1.0 - a.wta_eps)
                nll = -(q * (lp + logw)).sum(-1)
            else:
                nll = -(logw + lp).logsumexp(-1)
            ww = w[it[i]] * gkw[i]
            loss = (nll * ww).sum() / ww.sum()
            if a.usage_entropy > 0:
                pw = logw.exp()
                for c in range(1, 6):
                    m = it[i] == c
                    if m.sum() > 8:
                        u = pw[m].mean(0)
                        loss = loss + a.usage_entropy * (u * u.clamp_min(1e-8).log()).sum()
            if a.aux_receiver > 0:
                r = recv_t[i]
                ok = (r >= 0) & (it[i] == 2)          # the planned receiver only matters on PASS rows
                if ok.any():
                    loss = loss + a.aux_receiver * torch.nn.functional.cross_entropy(pred[3][ok], r[ok])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        val = evaluate(*data["validation"], y7["validation"])
        score = float(np.mean([v["nll"] for k, v in val.items()]))
        hist.append({"epoch": epoch, "val": val})
        print(json.dumps({"epoch": epoch, "val_mean_nll": round(score, 4), "pass_angle": val["PASS"]["angle"]}), flush=True)
        if epoch < a.wta_epochs:
            continue
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "dims": dims, "const": const, "cfg": vars(a)}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=False)["model"])
    test = evaluate(*data["test"], y7["test"])
    (out / "result.json").write_text(json.dumps({"test": test, "history": hist}, indent=2))
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
