"""NumPy inference path of our r10 policy (league10 round-10 main), ported from the training code.

Training code: github rl-lab-m1011 branch messi-1011 (rllab.ppo Trainer._act one_opt, rllab.macro, rllab.engine1011,
soccerworld._engine.observation.get_obs_array, rllab.obs.ObsAdapter). Every function below names its source.
All arrays use the "view" of the training adapter: N = 22 players, index 0..10 = our team (model slot order),
11..21 = the opponents; the frame is our attack frame (we attack +x, attack_dir = +1 for us, -1 for them).
No JAX here: the network, the observation and the kick machine run in NumPy (float32).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

F = np.float32
HERE = pathlib.Path(__file__).resolve().parent

# soccerworld _engine/constants.py
NO_TEAM = NO_PLAYER = -1
DEPARTED_TAKER = -2
GK_HANDLING_RELEASE_OFFSET = 2
BALL_DEAD, BALL_ALIVE = 0, 1
RK_NONE, RK_KICKOFF, RK_THROWIN, RK_GOALKICK, RK_CORNER, RK_FREEKICK, RK_PENALTY, RK_OFFSIDE, RK_GK_HOLD = range(9)
(TOUCH_NONE, TOUCH_PASS, TOUCH_SHOOT, TOUCH_PASS_HEAD, TOUCH_SHOOT_HEAD, TOUCH_DRIBBLE, TOUCH_TACKLE, TOUCH_GK_CATCH,
 TOUCH_INTERCEPT, TOUCH_DEFLECT, TOUCH_PARRY) = range(11)
SELF_TOUCH_RELATION = 2.0
SLOT_INACTIVE, SLOT_ACTIVE, SLOT_SENT_OFF = 0.0, 1.0, 2.0
TAKER_BIT_PENDING, TAKER_BIT_SETPIECE, TAKER_BIT_THROW = 1.0, 2.0, 4.0
DEPARTED_TAKER_BIT_THROW, DEPARTED_TAKER_BIT_SETPIECE = 1.0, 2.0
DIV_EPS, SAFE_NORM_EPS = 1.0e-9, 1.0e-18
# contact codes (identical in messi 722bc62 and footballworld)
MECH_NONE, MECH_FOOT, MECH_HEAD = 0, 1, 2
OUT_NONE, OUT_RELEASE, OUT_TRAP, OUT_INTERCEPTION, OUT_TACKLE_WON, OUT_DEFLECTION, OUT_CATCH, OUT_PARRY, OUT_FOUL, OUT_MISCONTROL = range(10)
# messi 722bc62 ActionIntent (the training adapter's numbers): MOVE 0 CONTROL 1 PASS 2 SHOOT 3 CHALLENGE 4
M_MOVE, M_CONTROL, M_PASS, M_SHOOT, M_CHALLENGE = range(5)
# footballworld ActionIntent: MOVE 0 CONTROL 1 PASS 2 SHOT 3 CLEAR 4 CHALLENGE 5
MESSI_TO_FW = np.array([0, 1, 2, 3, 5], np.int32)
# rllab.macro
MAX_N, KICK_NONE, KICK_SHOOT, KICK_DRIBBLE, KICK_CLEAR, KICK_PASS0 = 11, 0, 1, 2, 3, 4
K = KICK_PASS0 + MAX_N
R_NEAR, PASS_LEAD_S, OPT_NEAR, WIDE_SCALE = 2.0, 0.4, 2.0, 100.0
TOUCH_KICKS = (1, 2, 3, 4, 5, 6, 8)
_ang = np.arange(8) * (np.pi / 4)
_DIRS = np.stack([np.cos(_ang), np.sin(_ang)], -1).astype(F)
# rllab.engine1011
OFFICIAL, K_SHOOT, K_DRIBBLE, K_PASS, K_CLEAR = 2.0, 7.0, 8.0, 9.0, 10.0
KICK_V, CTRL_V, OLD_SPIN, NEW_SPIN = 34.76, 9.0, 78.4, 150.0
KICK_GATE_THRESHOLD = 0.5


def load_consts(d=HERE):
    J = json.loads((pathlib.Path(d) / "consts.json").read_text())
    Z = dict(np.load(pathlib.Path(d) / "consts.npz"))
    return J, Z


# ---------------------------------------------------------------- small math (soccerworld spatial.py / tactics.py)
def safe_norm(v, axis=-1, keepdims=False):
    return np.sqrt(np.sum(v * v, axis=axis, keepdims=keepdims) + F(SAFE_NORM_EPS)).astype(F)


def sw_unit(v):
    return (v / safe_norm(v, keepdims=True)).astype(F)


def linf(v, axis=-1):
    return np.max(np.abs(v), axis=axis)


def stretch_encode(unit_dir, frac):
    return (unit_dir * (frac / (linf(unit_dir) + F(DIV_EPS)))[..., None]).astype(F)


def m_unit(v):   # rllab.macro._unit
    return (v / (np.linalg.norm(v, axis=-1, keepdims=True) + F(1e-6))).astype(F)


def rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1).astype(F)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(F)


def shot_xg(src, opp_pos, opp_mask, o_gk_mask, hx, goal_w, b0=1.6, b_ang=1.7, b_dist=0.09, b_obs=1.3, b_gk=1.1):
    """soccerworld rule_policy/tactics.shot_xg, src (n,2), opp (n,O,2)."""
    q = src[:, None, :]
    G = np.array([hx, 0.0], F)
    to_goal = G[None, None, :] - q
    d = safe_norm(to_goal)
    aL = sw_unit(np.array([hx, goal_w * 0.5], F)[None, None, :] - q)
    aR = sw_unit(np.array([hx, -goal_w * 0.5], F)[None, None, :] - q)
    ang = np.arccos(np.clip(np.sum(aL * aR, -1), -1.0, 1.0))
    gdir = to_goal / (d[:, :, None] + F(DIV_EPS))
    rel = opp_pos[:, None, :, :] - q[:, :, None, :]
    along = np.einsum("nkod,nkd->nko", rel, gdir)
    perp = safe_norm(rel - along[..., None] * gdir[:, :, None, :])
    in_cone = opp_mask[:, None, :] & (along > 0.3) & (along < d[:, :, None]) & (perp < 2.2)
    w_near = np.clip(1.0 - along / (d[:, :, None] + F(DIV_EPS)), 0.0, 1.0)
    obs = np.sum(np.where(in_cone & (~o_gk_mask[:, None, :]), w_near, 0.0), -1)
    gk_block = np.sum(np.where(in_cone & o_gk_mask[:, None, :], w_near, 0.0), -1)
    return sigmoid(b0 + b_ang * ang - b_dist * d - b_obs * obs - b_gk * gk_block)[:, 0]


def pressure(q, opp_pos, opp_vel, opp_mask, tau=5.0, lead=0.35):
    of = opp_pos + opp_vel * F(lead)
    d = safe_norm(q[:, None, None, :] - of[:, None, :, :])
    w = np.exp(-d / F(tau)) * opp_mask[:, None, :]
    return np.sum(w, -1)[:, 0].astype(F)


# ---------------------------------------------------------------- actor (rllab.macro.MacroActor, agent._encode/_recur)
class Actor:
    """MacroActor(n=11, id_dim=11, cmove, lstm=256, n_kick=17, wide_cols=(12, 27)) forward pass in NumPy."""

    def __init__(self, path, wide_cols):
        P = dict(np.load(path))
        self.p = {k.replace("params/", ""): v.astype(F) for k, v in P.items()}
        self.wide = np.asarray(wide_cols, np.int64)
        p = self.p
        c = "OptimizedLSTMCell_0/"
        self.wi = np.concatenate([p[c + f"i{g}/kernel"] for g in "ifgo"], -1)
        self.wh = np.concatenate([p[c + f"h{g}/kernel"] for g in "ifgo"], -1)
        self.b = np.concatenate([p[c + f"h{g}/bias"] for g in "ifgo"], -1)

    def d(self, i, x):
        return (x @ self.p[f"Dense_{i}/kernel"] + self.p[f"Dense_{i}/bias"]).astype(F)

    def mlp(self, i, x, depth=2):
        for j in range(depth):
            x = np.maximum(self.d(i + j, x), 0.0)
        return x

    def __call__(self, o, carry):
        """o = dict(self_ (n,4), tokens (n,22,28), mask (n,22), ball (n,11), ctx (n,29)); carry (n, 512) = [c, h]."""
        n = o["self_"].shape[0]
        tok = np.maximum(self.d(0, o["tokens"]), 0.0)
        tok = np.maximum(self.d(1, tok), 0.0)
        rel = o["tokens"][..., 21]

        def pool(sel):
            m = (sel & o["mask"])[..., None]
            cnt = np.maximum(m.sum(-2), 1.0)
            mean = (tok * m).sum(-2) / cnt
            mx = np.where(m, tok, F(-1e9)).max(-2)
            mx = np.where(m.any(-2), mx, 0.0)
            return np.concatenate([mean, mx], -1).astype(F)

        eye = np.eye(n, 11, dtype=F)
        h = np.concatenate([self.mlp(2, o["self_"]), self.mlp(4, eye, 1), self.mlp(5, o["ball"]), pool(rel > 0), pool(rel < 0),
                            self.mlp(7, o["ctx"])], -1).astype(F)
        x = np.maximum(self.d(9, h), 0.0)
        c, hh = carry[:, :256], carry[:, 256:]
        a = (x @ self.wi + hh @ self.wh + self.b).astype(F)
        i, f, g, oo = np.split(a, 4, -1)
        c = (sigmoid(f) * c + sigmoid(i) * np.tanh(g)).astype(F)
        hh = (sigmoid(oo) * np.tanh(c)).astype(F)
        z = self.mlp(10, hh)
        mu = self.d(12, z)
        ls = np.broadcast_to(self.p["move_log_std"], mu.shape)
        d2 = o["tokens"][..., :2]
        dist = np.sum(d2 * d2, -1) + np.where(o["mask"], 0.0, 1e9)
        own = np.argmin(dist, -1)
        tk = o["tokens"][np.arange(n), own]
        feat = tk[:, self.wide].astype(F)
        zk = np.concatenate([z, feat], -1)
        kick = self.d(13, zk)
        kw = self.p["Dense_13/kernel"][-len(self.wide):]
        kick = (kick + (WIDE_SCALE - 1.0) * (feat @ kw)).astype(F)
        return np.concatenate([mu, ls], -1).astype(F), kick, np.concatenate([c, hh], -1).astype(F)


# ---------------------------------------------------------------- observation (soccerworld Observation.get_obs_array)
class ObsBuilder:
    def __init__(self, J, Z):
        self.J, self.Z = J, Z
        e = J["e_cfg"]
        self.e = e
        self.fh = np.asarray(J["field_half"], F)
        self.N = J["N"]
        self.n = J["n"]
        self.game_duration = F(J["game_duration"])
        self.control_fps = F(J["control_fps"])
        self.layout_norm = F(J["layout_scale"])
        self.poss_window = F(J["control_fps"] * J["possession_context_seconds"])
        A = J["adapter"]
        self.A = A
        self.anchor_scale, self.player_scale, self.ball_scale = Z["anchor_scale"], Z["player_scale"], Z["ball_scale"]
        self.pitch = Z["pitch"].astype(F)
        self.cool_scale = F(e["cooldown_substeps"] + e["challenge_cooldown_extra"])

    @staticmethod
    def relation(v, team):   # _team_relation: observer team (rows) vs team code
        return np.where(team < 0, 0.0, np.where(v["team_id"] == team, 1.0, -1.0)).astype(F)

    def get_obs(self, v, rows):
        """Rows ``rows`` of get_obs_array (bench size 0)."""
        e, N = self.e, self.N
        idx = np.arange(N)
        att = v["attack_dir"][rows][:, None].astype(F)
        pos, vel = v["player_pos"], v["player_vel"]
        anchor = np.concatenate([pos[rows] / self.fh * att, vel[rows] / F(e["norm_player_vel"]) * att], 1)
        R = len(rows)

        def tok(x):
            return np.broadcast_to(np.asarray(x, F)[None, :], (R, N))[:, :, None]

        rel_pos = (pos[None] - pos[rows][:, None]) * att[:, :, None] / self.fh
        rel_vel = (vel[None] - vel[rows][:, None]) * att[:, :, None] / F(e["norm_player_vel"])
        role_world = v["role_pos"] * v["attack_dir"][:, None]
        role_tok = role_world[None] * att[:, :, None] / self.fh
        form_world = v["formation_home"] * v["attack_dir"][:, None]
        form_tok = form_world[None] * att[:, :, None] / self.fh
        layout_tok = v["layout_index"][v["team_id"]].astype(F) / self.layout_norm
        team_relation = np.where(v["team_id"][None, :] == v["team_id"][rows][:, None], 1.0, -1.0).astype(F)
        status = np.where(v["sent_off"], SLOT_SENT_OFF, np.where(v["on_pitch"], SLOT_ACTIVE, SLOT_INACTIVE)).astype(F)
        pend = (idx == v["pending_taker"]) & (v["pending_taker"] >= 0)
        sp = (idx == v["setpiece_taker"]) & (v["setpiece_taker"] >= 0)
        th = (idx == v["throw_taker"]) & (v["throw_taker"] >= 0)
        taker = pend * TAKER_BIT_PENDING + sp * TAKER_BIT_SETPIECE + th * TAKER_BIT_THROW
        players = np.concatenate([
            rel_pos, rel_vel, tok(v["stamina_short"]), tok(v["stamina_long"]), tok(v["endurance_factor"]),
            tok(v["cooldown"] / self.cool_scale), tok(v["contact_lock_t"] / F(e["contact_lock_substeps"])),
            tok(v["aerial_recovery_t"] / F(e["aerial_attempt_lock_substeps"])), tok(v["ctrl_lock_t"] / F(e["ctrl_lock_substeps"])),
            tok(v["yellow_cards"]), tok(v["offside_flag"]), role_tok, tok(1.0 / (1.0 + v["role_pos_count"])), form_tok,
            tok(layout_tok), tok(status), tok(taker), team_relation[:, :, None], tok(v["vmax"] / F(e["norm_player_vel"])),
            tok(v["player_ctrl"]), tok(v["reach_z"] / F(e["norm_body_z"])), tok(v["head_z"] / F(e["norm_body_z"])),
            tok(v["gk_indices"])], -1).astype(F)
        active = v["on_pitch"] & ~v["sent_off"]
        players = players * active[None, :, None].astype(F)
        players[:, :, self.A["status_col"]] = status[None, :]
        # ball
        b_rel_pos = (v["ball_pos"][None, :2] - pos[rows]) * att / self.fh
        b_rel_vel = (v["ball_vel"][None, :2] - vel[rows]) * att / F(e["norm_ball_vel"])
        bz = np.full((R, 1), v["ball_pos"][2] / F(e["norm_ball_z"]), F)
        bvz = np.full((R, 1), v["ball_vel"][2] / F(e["norm_ball_vel"]), F)
        spin = np.broadcast_to(v["ball_spin"], (R, 3)).copy().astype(F)
        spin[:, :2] *= att
        spin /= F(e["norm_spin"])
        alive = np.full((R, 1), float(v["ball_state"] == BALL_ALIVE), F)
        vr = {k: v[k][rows] if k == "team_id" else v[k] for k in ("team_id",)}
        poss_rel = self.relation(vr, v["poss_team"])[:, None]
        ball = np.concatenate([b_rel_pos, bz, b_rel_vel, bvz, spin, alive, poss_rel], -1).astype(F)
        # context
        kind = v["restart_kind"]
        window = e["penalty_substeps"] if kind == RK_PENALTY else (e["gk_hold_substeps"] if kind == RK_GK_HOLD else e["restart_substeps"])
        departed = float(v["throw_taker"] == DEPARTED_TAKER) * DEPARTED_TAKER_BIT_THROW + float(v["setpiece_taker"] == DEPARTED_TAKER) * DEPARTED_TAKER_BIT_SETPIECE
        lt_rel = self.relation(vr, v["last_touch_team"])
        was_self = (v["last_touch_actor"] >= 0) & (np.asarray(rows) == v["last_touch_actor"])
        lt_rel = np.where(was_self, SELF_TOUCH_RELATION, lt_rel)
        # Observation._normalize_gk_handling_latch is applied by the caller of get_obs_array? (no: env.get_obs_array applies it)
        hc = v["gk_handling_restricted_team"]
        live_open = (v["ball_state"] == BALL_ALIVE) and not (v["restart_t"] > 0)
        hc = hc if (0 <= hc < 4 and live_open) else NO_TEAM
        h_team = hc - GK_HANDLING_RELEASE_OFFSET if hc >= GK_HANDLING_RELEASE_OFFSET else hc
        h_scale = 2.0 if hc >= GK_HANDLING_RELEASE_OFFSET else 1.0
        gk_rel = self.relation(vr, h_team) * h_scale if hc >= 0 else np.zeros(R, F)
        tid = v["team_id"][rows]
        score_diff = (v["score"][tid] - v["score"][1 - tid]) / F(e["norm_score"])
        sh_ko = np.where(tid == (1 - v["kickoff_team"]), 1.0, -1.0)
        sq = v["squad"]
        sq_cols = []
        for name in ("subs_remaining", "sub_windows_used", "sub_window_open", "bench_available", "bench_gk_available", "layout_hold_elapsed"):
            val = np.asarray(sq[name], F)
            sq_cols += [val[tid][:, None], val[1 - tid][:, None]]
        full = lambda x: np.full((R, 1), x, F)  # noqa: E731
        ctx = np.concatenate([
            self.relation(vr, v["restart_team"])[:, None], full(kind), full(v["restart_t"] / window), full(float(v["restart_indirect"])),
            full(departed), self.relation(vr, v["pass_team"])[:, None], full(float(v["pass_t"] > 0)),
            full(np.clip(1.0 - v["t"] / self.game_duration, 0.0, 1.0)), full(np.clip(v["possession_t"] / self.poss_window, 0.0, 1.0)),
            self.relation(vr, v["previous_poss_team"])[:, None], lt_rel[:, None], full(v["last_touch_code"]), gk_rel[:, None],
            score_diff[:, None], sh_ko[:, None], *sq_cols], -1).astype(F)
        rowmask = active[rows].astype(F)[:, None]
        anchor, ball, ctx = anchor * rowmask, ball * rowmask, ctx * rowmask
        players = players * rowmask[:, :, None]
        players[np.arange(R), np.asarray(rows), self.A["status_col"]] = status[rows]
        return anchor.astype(F), players.astype(F), ball.astype(F), ctx.astype(F), status

    def adapt(self, anchor, players, ball, ctx, offside):
        """rllab.obs.ObsAdapter (offside_col) + Trainer.with_offside: players (R,22,27) -> Obs dict."""
        R = players.shape[0]
        mask = players[..., self.A["status_col"]] == SLOT_ACTIVE
        tok = players * self.player_scale
        tok = np.concatenate([tok, np.broadcast_to(offside.astype(F)[None, :, None], (R, self.N, 1))], -1)
        return {"self_": (anchor * self.anchor_scale).astype(F), "tokens": tok.astype(F), "mask": mask,
                "ball": (ball * self.ball_scale).astype(F),
                "ctx": np.concatenate([ctx, np.broadcast_to(self.pitch, (R, 2))], -1).astype(F)}


# ---------------------------------------------------------------- Law-11 predicate (messi core/offside.py)
def front_support(pos_x, body_fwd, attack_dir_teams):
    half_core = 0.5 * (0.50 - 0.20)
    torso_r = 0.5 * 0.20
    sh = -body_fwd[:, 1]
    centre = attack_dir_teams[:, None] * pos_x[None, :]
    torso = centre + half_core * np.abs(sh)[None, :] + torso_r
    head = centre + 0.10
    foot = centre + np.abs(body_fwd[:, 0])[None, :] * 0.30
    return np.maximum(np.maximum(torso, head), foot).astype(F)


def offside_snapshot(v, team, actor):
    N = v["player_pos"].shape[0]
    idx = np.arange(N)
    support = front_support(v["player_pos"][:, 0], v["body_fwd"], np.array([1.0, -1.0], F))
    front = support[team]
    active = v["on_pitch"] & ~v["sent_off"]
    opp = active & (v["team_id"] != team)
    two = opp.sum() >= 2
    cand = np.where(opp, front, -np.inf)
    first = int(np.argmax(cand))
    second = np.max(np.where(opp & (idx != first), front, -np.inf))
    ball_front = (1.0 if team == 0 else -1.0) * v["ball_pos"][0] + 0.11
    return two & active & (v["team_id"] == team) & (idx != actor) & (front > 0.0) & (front > ball_front) & (front > second)


# ---------------------------------------------------------------- macro helpers (rllab.macro), view-based
def barred(v, team, n):
    i = team * n + np.arange(n)
    return (i == v["setpiece_taker"]) | (i == v["throw_taker"])


def ball_holder(v, team, n, skip=None):
    sl = slice(team * n, (team + 1) * n)
    act = (v["on_pitch"] & ~v["sent_off"])[sl]
    if skip is not None:
        act = act & ~skip
    db = np.where(act, np.linalg.norm(v["player_pos"][sl] - v["ball_pos"][None, :2], axis=-1), np.inf)
    lt = v["last_touch_actor"] - team * n
    lc = int(np.clip(lt, 0, n - 1))
    ok = (v["poss_team"] == team) and (0 <= lt < n) and act[lc] and (db[lc] < R_NEAR)
    i = lc if ok else int(np.argmin(db))
    return (np.arange(n) == i) & act


def offside_flags(v, n):
    out = []
    for t in (0, 1):
        skip = barred(v, t, n)
        h = int(np.argmax(ball_holder(v, t, n, skip))) + t * n
        out.append(offside_snapshot(v, t, h)[t * n:(t + 1) * n])
    return np.concatenate(out)


class Machine:
    """Masks, option timers and the 8-number action of our team (team 0 of the view), as rllab.macro + Trainer._act one_opt."""

    def __init__(self, J, Z, fps):
        self.J, self.n = J, J["n"]
        km = J["km"]
        self.km = km
        self.hx, self.goal_w = F(km["hx"]), F(km["goal_w"])
        self.loft_R, self.loft_v, self.drive_R, self.drive_v = Z["loft_R"], Z["loft_v"], Z["drive_R"], Z["drive_v"]
        self.shot_d, self.shot_l = Z["shot_d"], Z["shot_l"]
        # option lengths and the pass commitment in control steps of THIS environment's rate (seconds kept)
        durs = J["drib_opt_s"]
        self.nk = J["nk"]
        steps = [0] * (K + len(durs) - 1)
        steps[KICK_DRIBBLE] = int(round(durs[0] * fps))
        for j, d in enumerate(durs[1:], 1):
            steps[K + j - 1] = int(round(d * fps))
        self.opt_steps = np.asarray(steps, np.int32)
        self.commit_t = int(round(J["pass_commit_s"] * fps))

    def masks(self, v, agency):
        n = self.n
        can, forced, move_on = agency
        j = np.arange(MAX_N)
        mate_ok = (v["on_pitch"] & ~v["sent_off"])[:n]
        pass_ok = (j[None, :] < n) & (j[None, :] != np.arange(n)[:, None]) & mate_ok[None, :]
        kinds = np.concatenate([(~forced)[:, None], np.broadcast_to(can[:, None], (n, KICK_PASS0 - 1)), can[:, None] & pass_ok,
                                np.broadcast_to(can[:, None], (n, self.nk - K))], 1)
        return kinds, move_on

    @staticmethod
    def none_only(kmask, sel):
        return np.where((sel & kmask[:, KICK_NONE])[:, None], np.arange(kmask.shape[-1]) == KICK_NONE, kmask)

    @staticmethod
    def mate_opt_mask(kmask, run):
        mate = (np.sum(run) - run) > 0
        block = mate & kmask[:, KICK_NONE]
        return np.where(block[:, None], np.arange(kmask.shape[-1]) == KICK_NONE, kmask)

    @staticmethod
    def opt_mask(kmask, run):
        idx = np.arange(kmask.shape[-1])
        sel = np.where(kmask[:, KICK_DRIBBLE], KICK_DRIBBLE, KICK_NONE)
        return np.where(run[:, None], idx == sel[:, None], kmask)

    def opt_running(self, left, v, skip, holder_only=True):
        n = self.n
        sl, op = slice(0, n), slice(n, 2 * n)
        d = np.linalg.norm(v["player_pos"][sl][:, None] - v["player_pos"][op][None], axis=-1)
        act_op = (v["on_pitch"] & ~v["sent_off"])[op]
        d = np.where(act_op[None, :], d, np.inf)
        alive = v["ball_state"] == BALL_ALIVE
        run = (left > 0) & alive & (v["poss_team"] != 1) & (np.min(d, axis=1) >= OPT_NEAR)
        if holder_only:
            run = run & ball_holder(v, 0, n, skip)
        return run & ~skip

    def commit_running(self, left, v):
        n = self.n
        fired = (left > -self.commit_t) | np.isin(v["touch"][:n], TOUCH_KICKS)
        mine = v["last_touch_actor"] == np.arange(n)
        return (left < 0) & fired & mine & (v["ball_state"] == BALL_ALIVE) & (v["poss_team"] != 1)

    def commit_next(self, nxt, left, running, kk):
        passed = (kk >= KICK_PASS0) & (kk < K)
        return np.where(running, left + 1, np.where(passed, -self.commit_t, nxt)).astype(np.int32)

    def opt_next(self, left, run, kk, start_ok):
        new = np.maximum(self.opt_steps[kk] - 1, 0)
        new = np.where(start_ok, new, 0)
        return np.where(run, left - 1, new).astype(np.int32)

    def opt_active(self, run, kk, kmask, start_ok):
        picked = kmask[np.arange(len(kk)), kk]
        return run | ((self.opt_steps[kk] > 0) & picked & start_ok)

    def goal_steer(self, v, fetch=1.0):
        n = self.n
        p = v["player_pos"][:n]
        b = v["ball_pos"][None, :2]
        db = np.linalg.norm(p - b, axis=-1)
        w = np.where((db > fetch)[:, None], b - p, np.array([self.hx, 0.0], F)[None] - b)
        w = w / (np.linalg.norm(w, axis=-1, keepdims=True) + 1e-6)
        return (1 + np.argmax(w @ _DIRS.T, axis=-1)).astype(np.int32)

    def noise_scale(self, v, is_shot):
        n = self.n
        me = v["player_pos"][:n]
        opp = np.broadcast_to(v["player_pos"][n:][None], (n, n, 2))
        opp_v = np.broadcast_to(v["player_vel"][n:][None], (n, n, 2))
        on = np.broadcast_to((v["on_pitch"] & ~v["sent_off"])[n:][None], (n, n))
        gk = np.broadcast_to((v["gk_indices"][n:] == 1)[None], (n, n))
        xg = shot_xg(me, opp, on, gk, self.hx, self.goal_w)
        press = pressure(me, opp, opp_v, on.astype(F))
        km = self.km
        shot_s = km["sn_base"] + km["sn_xg"] * (1.0 - xg) + km["sn_press"] * np.clip(press, 0.0, 1.0)
        ball_d = np.linalg.norm(me - v["ball_pos"][:2], axis=-1)
        return np.where(is_shot, shot_s, 0.04 + 0.0028 * ball_d).astype(F)

    def action(self, v, kick_idx, move_idx=None, cmove=None, rng=None, drib_goal=False, noise=None):
        """KickMachine.action for team 0 of the view (adir = +1). Returns (n, 8). ``noise`` = (dir normals, launch normals)."""
        n = self.n
        pos, vel = v["player_pos"][:n], v["player_vel"][:n]
        ball = v["ball_pos"][:2].astype(F)
        if cmove is None:
            mdir = np.concatenate([np.zeros((1, 2), F), _DIRS, _DIRS], 0)
            mpow = np.concatenate([np.zeros(1), np.ones(8), 0.5 * np.ones(8)]).astype(F)
            mv_dir = mdir[move_idx]
            mv = stretch_encode(mv_dir, mpow[move_idx])
            moving = mpow[move_idx] > 0
        else:
            mv = np.tanh(cmove).astype(F)
            mv_dir = m_unit(mv)
            moving = np.max(np.abs(mv), -1) > 0.05
        goal = np.stack([np.full(n, self.hx), np.zeros(n)], -1).astype(F)
        gk = v["gk_indices"][n:] == 1
        post = self.goal_w / 2 - 0.6
        k_ = np.sum(np.where(gk[:, None], v["player_pos"][n:], 0.0), 0) / max(gk.sum(), 1)
        ang = lambda q: np.arctan2(q[1] - ball[1], max(q[0] - ball[0], 0.1))  # noqa: E731
        gap = lambda y: abs(ang(np.array([self.hx, y])) - ang(k_))  # noqa: E731
        if self.km["aim_gap"]:
            aim_y = post if gap(post) > gap(-post) else -post
        else:
            gk_y = k_[1]
            aim_y = (-1.0 if gk_y > 0 else 1.0) * post
        shot_tgt = goal.copy()
        shot_tgt[:, 1] = aim_y
        d_shot = np.linalg.norm(shot_tgt - ball, axis=-1)
        mates = np.pad(pos + PASS_LEAD_S * vel, ((0, MAX_N - n), (0, 0)))
        j = np.clip(kick_idx - KICK_PASS0, 0, MAX_N - 1)
        pass_tgt = mates[j]
        d_pass = np.linalg.norm(pass_tgt - ball, axis=-1)
        d_goal = np.linalg.norm(goal - ball, axis=-1)
        drib_dir = m_unit(goal - ball) if drib_goal else np.where(moving[:, None], mv_dir, m_unit(goal - ball))
        speed = np.linalg.norm(vel, axis=-1)
        k = np.where(kick_idx >= K, KICK_DRIBBLE, kick_idx)
        is_shot, is_drib, is_clear = k == KICK_SHOOT, k == KICK_DRIBBLE, k == KICK_CLEAR
        dir_w = np.where(is_shot[:, None], m_unit(shot_tgt - ball),
                         np.where(is_drib[:, None], drib_dir, np.where(is_clear[:, None], m_unit(goal - ball), m_unit(pass_tgt - ball))))
        f2b, dmax = self.km["f2b_max"], self.km["drib_max"]
        pw = np.where(is_shot, self.km["shot_pow"],
                      np.where(is_drib, np.clip((speed + 1.5) / f2b, 0.03, (dmax - 0.5) / f2b),
                               np.where(is_clear, np.clip(np.interp(np.clip(d_goal, 20.0, 42.0), self.loft_R, self.loft_v) / f2b, 0.15, 1.0),
                                        np.clip(np.interp(d_pass, self.drive_R, self.drive_v) / f2b, 0.12, 1.0))))
        launch = np.where(is_shot, np.interp(d_shot, self.shot_d, self.shot_l),
                          np.where(is_drib, 0.0, np.where(is_clear, self.km["loft_l"], self.km["drive_l"])))
        back = np.where(is_shot, -0.22, 0.0)
        if self.km["noise"] and noise is not None:
            sd = self.noise_scale(v, is_shot)
            dir_w = rot(dir_w, sd * noise[0])
            launch = np.where(is_shot, launch + sd * noise[1] / self.km["launch_span"], launch)
        kv = stretch_encode(dir_w.astype(F), pw.astype(F))
        gate = np.where(k == KICK_NONE, 0.0, np.where(is_shot, K_SHOOT, np.where(is_drib, K_DRIBBLE, np.where(is_clear, K_CLEAR, K_PASS))))
        return np.stack([gate, mv[:, 0], mv[:, 1], kv[:, 0], kv[:, 1], 2.0 * np.clip(launch, 0.0, 1.0) - 1.0, np.zeros(n), back],
                        axis=1).astype(F)


def sample_kick(rng, logits, mask):
    """jax.random.categorical over the allowed kinds (Gumbel-max), NumPy random stream."""
    lg = np.where(mask, logits, -1e9).astype(np.float64)
    g = -np.log(-np.log(rng.uniform(1e-12, 1.0, lg.shape)))
    return np.argmax(lg + g, -1).astype(np.int32)


def touch_code(mech, intent, outcome, actor):
    """rllab.engine1011._touch_code with the messi intent numbers (SHOOT 3; footballworld SHOT is also 3)."""
    head = mech == MECH_HEAD
    if intent == M_SHOOT:
        kick = TOUCH_SHOOT_HEAD if head else TOUCH_SHOOT
    else:
        kick = TOUCH_PASS_HEAD if head else TOUCH_PASS
    code = kick if outcome == OUT_RELEASE else TOUCH_DEFLECT
    if outcome == OUT_TRAP:
        code = TOUCH_DRIBBLE
    if outcome == OUT_INTERCEPTION:
        code = TOUCH_INTERCEPT
    if outcome in (OUT_TACKLE_WON, OUT_FOUL):
        code = TOUCH_TACKLE
    if outcome == OUT_CATCH:
        code = TOUCH_GK_CATCH
    if outcome == OUT_PARRY:
        code = TOUCH_PARRY
    return code if actor >= 0 else TOUCH_NONE


def intents(act8, v, fw, n):
    """rllab.engine1011.Env1011.intents for OUR outfield rows, in our attack frame (footballworld turns both axes itself).

    act8 (n, 8) our numbers; fw = dict of footballworld facts in view order (see policy.py: held, taker, pass_only,
    opp_car (n,), ball_live, ball_z, ball_vel3 (3,), height (n,), vel (n, 2)). Returns (messi intent (n,), 7 numbers (n, 7))."""
    g = act8[:, 0]
    x = np.clip(act8[:, 1:], -1.0, 1.0)
    mv, kv = x[:, 0:2], x[:, 2:4]
    launch, spin = x[:, 4].copy(), x[:, 5:7]
    pw = np.max(np.abs(kv), -1)
    native = (g >= OFFICIAL) & (g < K_SHOOT)
    auto = (g > KICK_GATE_THRESHOLD) & (g < OFFICIAL)
    shoot, drib = g == K_SHOOT, (g == K_DRIBBLE) | (auto & (pw * KICK_V < 9.0))
    want = auto | (g >= K_SHOOT)
    it = np.where(want, np.where(shoot, M_SHOOT, np.where(drib, M_CONTROL, M_PASS)), M_MOVE)
    holder = fw["holder"]
    taker = fw["taker"]
    it = np.where(want & (taker | holder) & ((it == M_CONTROL) | (fw["pass_only"] & (it == M_SHOOT))), M_PASS, it)
    it = np.where(want & fw["opp_car"] & ~taker & ~holder, M_CHALLENGE, it)
    # (keeper rows: hands / claim / retouch are the rule keeper's; not computed here)
    kd = kv / np.maximum(np.linalg.norm(kv, axis=-1, keepdims=True), 1e-9)
    relv = pw[:, None] * KICK_V * kd - fw["vel"]
    rp_ = np.linalg.norm(relv, axis=-1)
    rd = relv / np.maximum(rp_, 1e-9)[:, None]
    rel_kv = rd / np.maximum(np.max(np.abs(rd), -1, keepdims=True), 1e-9) * np.minimum(rp_ / CTRL_V, 1.0)[:, None]
    ctl = it == M_CONTROL
    z = fw["ball_z"]
    low = -(0.21 + 0.79 * np.clip((z - 0.11) / 0.89, 0.0, 1.0))
    ang = low + 0.5 * (launch + 1.0) * (1.0 - low)
    goal_v = pw[:, None] * KICK_V * np.concatenate([np.cos(ang)[:, None] * kd, np.sin(ang)[:, None]], -1)
    bv = np.broadcast_to(fw["ball_vel3"][None, :], (n, 3))
    dv = goal_v - bv
    dn = np.linalg.norm(dv, axis=-1)
    da = np.clip(np.arcsin(np.clip(dv[:, 2] / np.maximum(dn, 1e-9), -1.0, 1.0)), low, 1.0)
    dh = dv[:, :2] / np.maximum(np.linalg.norm(dv[:, :2], axis=-1, keepdims=True), 1e-9)
    foot = want & ((it == M_PASS) | (it == M_SHOOT)) & fw["ball_live"] & ~taker & ~holder & (z <= 0.55 * fw["height"] + 0.11)
    moving = foot & (np.linalg.norm(fw["ball_vel3"]) > 1e-3)
    pw = np.where(moving, np.minimum(dn / KICK_V, 1.0), pw)
    kv = np.where(moving[:, None], dh / np.maximum(np.max(np.abs(dh), -1, keepdims=True), 1e-9) * pw[:, None], kv)
    launch = np.where(moving, 2.0 * (da - low) / (1.0 - low) - 1.0, launch)
    kv = np.where((ctl & want)[:, None], rel_kv, kv)
    kv = np.where((ctl & ~want)[:, None], 0.0, kv)
    flat = 2.0 * 0.21 / 1.21 - 1.0
    launch = np.where(ctl, flat, launch)
    spin = spin * np.minimum(OLD_SPIN / (NEW_SPIN * np.maximum(pw, 0.05)), 1.0)[:, None]
    cont = np.concatenate([mv, kv, launch[:, None], spin], -1)
    it = np.where(native, np.round(g - OFFICIAL).astype(np.int32), it).astype(np.int32)
    return it, cont.astype(F)
