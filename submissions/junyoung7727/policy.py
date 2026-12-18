"""MESSI league entry: our r10 policy (league10 round-10 main, trained with PPO self-play league on messi main 722bc62).

The trained network and its kick machine run unchanged (weights r10/actor.npz, constants r10/consts.*); this file only
converts the footballworld observation into the inputs the network saw in training and its outputs back into the
footballworld action. Details: CONVERSION.md. Goalkeeper rows: footballworld's built-in RulePolicy.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from r10 import core as C  # noqa: E402
from r10.view import ViewTracker, agency  # noqa: E402

F = np.float32
N_SIDE = 11


def _one_blas_thread():
    """Our matrices are tiny (11 x 512): a multi-threaded BLAS spends more time waking threads than computing
    (measured 0.75 ms per 11x512 matmul with other jobs on the machine). Use one BLAS thread in this process."""
    try:
        from threadpoolctl import threadpool_limits  # noqa: PLC0415
        threadpool_limits(1, user_api="blas")
        return "threadpoolctl"
    except Exception:  # noqa: BLE001
        pass
    try:   # NumPy's bundled OpenBLAS, found in the loaded libraries (Linux)
        import ctypes  # noqa: PLC0415
        with open("/proc/self/maps") as fh:
            libs = {line.split()[-1] for line in fh if "openblas" in line.lower()}
        for path in libs:
            if "openblas" not in path.lower():
                continue
            lib = ctypes.CDLL(path)
            for name in ("openblas_set_num_threads64_", "scipy_openblas_set_num_threads64_", "openblas_set_num_threads"):
                fn = getattr(lib, name, None)
                if fn is not None:
                    fn(1)
                    return name
    except Exception:  # noqa: BLE001
        pass
    return None


def assign(cost):
    """Minimum-cost perfect assignment (Hungarian method, square cost). Returns col of each row."""
    n = cost.shape[0]
    INF = 1e18
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col = np.zeros(n, np.int64)
    for j in range(1, n + 1):
        col[p[j] - 1] = j - 1
    return col


class Policy:
    def __init__(self, directory: str) -> None:
        d = pathlib.Path(directory) / "r10"
        self.blas = _one_blas_thread()
        self.J, self.Z = C.load_consts(d)
        self.actor = C.Actor(d / "actor.npz", self.J["tokens_wide_cols"])
        self.ob = C.ObsBuilder(self.J, self.Z)
        self.fps, self.sub_hz = 10.0, 80.0
        try:   # the environment's own clock (80 Hz physics, 10 Hz control by default)
            from footballworld.core.timebase import DEFAULT_TIMEBASE as TB  # noqa: PLC0415
            self.fps, self.sub_hz = float(TB.control_fps), float(round(1.0 / TB.dt_phys))
        except Exception:  # noqa: BLE001
            pass
        self.mach = C.Machine(self.J, self.Z, self.fps)
        self.rule = None
        try:
            from footballworld.submission import RulePolicy  # noqa: PLC0415
            self.rule = RulePolicy()
        except Exception:  # noqa: BLE001 (tests without footballworld)
            self.rule = None
        self.stats = {"steps": 0, "intent": np.zeros(6, np.int64), "kick_kind": np.zeros(5, np.int64)}
        import os  # noqa: PLC0415
        self.stats_every = int(os.environ.get("MESSI_ENTRY_STATS") or 0)
        import json  # noqa: PLC0415
        vf = pathlib.Path(directory) / "variant.json"
        self.V = json.loads(vf.read_text()) if vf.exists() else {}   # research variants; empty = r10 as trained

    # ------------------------------------------------------------------ slots
    def _perm(self, team, observation, roster):
        """Model slot of each footballworld row, by the kick-off places (training slot k had one fixed role)."""
        n = N_SIDE
        valid = np.asarray(observation["valid"], bool)
        r = int(np.argmax(valid)) if valid.any() else 0
        pos = np.asarray(observation["self_state"]["position"][r], F)[None] + np.asarray(observation["players"]["relative_position"][r], F)
        gk = np.asarray(roster["is_goalkeeper"], bool)
        rp = self.Z["role_pos0"].astype(F)          # each player's training kick-off place, his own attack frame
        out = []
        for side, sign in ((team, 1.0), (1 - team, -1.0)):
            p = pos[side * n:(side + 1) * n] * sign           # their own attack frame
            ref = rp[:n] if side == team else rp[n:]
            cost = np.linalg.norm(p[:, None] - ref[None], axis=-1).astype(np.float64)
            g = gk[side * n:(side + 1) * n]
            ref_gk = np.arange(n) == 0                         # training: slot 0 is the goalkeeper
            cost += 1e4 * (g[:, None] != ref_gk[None, :])
            col = assign(cost)                                  # row r -> model slot col[r]
            perm = np.zeros(n, np.int64)
            perm[col] = np.arange(n)                            # model slot k -> row perm[k]
            out.append(perm)
        return out

    # ------------------------------------------------------------------ interface
    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self.team = int(team)
        self.perm_ours, self.perm_theirs = self._perm(self.team, observation, roster)
        clock = observation["match"]["clock"]
        self.tracker = ViewTracker(self.J, self.Z, self.team, self.perm_ours, self.perm_theirs, roster, fps=self.fps, sub_hz=self.sub_hz,
                                   regulation_ticks=2 * int(np.max(clock["period_duration_ticks"])))
        self.carry = np.zeros((N_SIDE, 512), F)
        self.opt = np.zeros(N_SIDE, np.int32)
        self.rng = np.random.default_rng(20261215 + 7919 * self.team + int(np.sum(roster["player_id"])))
        if self.rule is not None:
            self.rule.reset(team, observation, roster)

    def step_model(self, v, fw):
        """One control step of the trained policy on the view (model slot order). Returns messi intent, 7 numbers, extras."""
        n = N_SIDE
        anchor, players, ball, ctx, _ = self.ob.get_obs(v, list(range(n)))
        off = C.offside_flags(v, n)
        o = self.ob.adapt(anchor, players, ball, ctx, off)
        move_out, kick_out, self.carry = self.actor(o, self.carry)
        can, forced, move_on = agency(v, fw, n)
        m = self.mach
        kmask, move_on = m.masks(v, (can, forced, move_on))
        skip = C.barred(v, 0, n)
        hold = C.ball_holder(v, 0, n, skip)
        op = self.opt
        run = m.opt_running(op, v, skip)
        kmask = m.none_only(kmask, skip)
        kmask = m.mate_opt_mask(kmask, run)
        cr = m.commit_running(op, v)
        kmask = m.none_only(kmask, cr)
        km2 = m.opt_mask(kmask, run)
        u = move_out[:, :2] + F(self.V.get("move_noise", 1.0)) * np.exp(move_out[:, 2:]) * self.rng.standard_normal((n, 2)).astype(F)
        kk = C.sample_kick(self.rng, kick_out, km2)
        if self.V.get("kick") == "greedy":   # most probable allowed kick kind (the sample above keeps the random stream unchanged)
            kk = np.argmax(np.where(km2, kick_out, -1e9), -1).astype(np.int32)
        noise = (self.rng.standard_normal(n).astype(F), self.rng.standard_normal(n).astype(F))
        if self.V.get("kick_noise", 1) == 0:   # research: no kick execution error of our own (the draws above keep the random stream)
            noise = None
        act = m.action(v, kk, cmove=u, noise=noise)
        active = m.opt_active(run, kk, km2, hold)
        act_s = m.action(v, kk, move_idx=m.goal_steer(v), drib_goal=True, noise=noise)
        act = np.where(active[:, None], act_s, act)
        nop = m.opt_next(op, run, kk, hold)
        self.opt = m.commit_next(nop, op, cr, kk)
        idx = np.arange(n)
        car = fw["possessor"]
        facts = dict(holder=fw["held"] & (idx == fw["keeper"]), taker=fw["active_r"] & (idx == fw["restart_taker"]),
                     pass_only=(fw["kind"] == C.RK_THROWIN) | bool(fw["indirect"]),
                     opp_car=np.full(n, car >= 0 and v["team_id"][car] != 0), ball_live=fw["ball_live"], ball_z=float(v["ball_pos"][2]),
                     ball_vel3=v["ball_vel"].astype(F), height=self.tracker.height[:n], vel=v["player_vel"][:n])
        it, cont = C.intents(act, v, facts, n)
        return it, cont, dict(o=o, kick_out=kick_out, move_out=move_out, kmask=kmask, km2=km2, kk=kk, u=u, act8=act)

    def act(self, observation: dict, roster: dict) -> dict:
        n = N_SIDE
        v, fw = self.tracker.update(observation)
        fl = self.V.get("stam_long_floor")
        if fl is not None:   # network input only (the engine keeps its own stamina)
            v = dict(v)
            v["stamina_long"] = np.maximum(v["stamina_long"], F(fl))
        sk = self.V.get("score_clip")
        if sk is not None:   # network input only: goal difference clipped to +-sk (training games rarely left +-3)
            v = dict(v)
            s = np.asarray(v["score"], np.int64)
            v["score"] = np.array([s[1] + int(np.clip(s[0] - s[1], -sk, sk)), s[1]], np.int64)
        it, cont, ex = self.step_model(v, fw)
        fw_it = C.MESSI_TO_FW[it]
        rows = self.perm_ours                                     # model slot k -> footballworld row rows[k]
        out = {"intent": np.zeros(n, np.int32), "move": np.zeros((n, 2), F), "force_to_ball": np.zeros((n, 2), F),
               "launch": np.zeros(n, F), "spin": np.zeros((n, 2), F)}
        out["intent"][rows] = fw_it
        out["move"][rows] = cont[:, 0:2]
        out["force_to_ball"][rows] = cont[:, 2:4]
        out["launch"][rows] = cont[:, 4]
        out["spin"][rows] = cont[:, 5:7]
        pc = self.V.get("pace")
        if pc:   # research: an outfield player low on short stamina, far from the ball, only moving -> cap his move power
            ix = np.asarray(observation["self_state"]["player_index"], np.int64)
            ss = np.asarray(observation["players"]["stamina_short"], F)[np.arange(n), ix]
            bd = np.linalg.norm(np.asarray(observation["ball"]["relative_state"], F)[:, :2], axis=-1)
            pw = np.max(np.abs(out["move"]), -1)
            sel = (ss < pc["s"]) & (bd > pc["ball_m"]) & (out["intent"] == 0) & (pw > pc["cap"])
            out["move"][sel] *= (pc["cap"] / pw[sel])[:, None]
            self.stats["paced"] = self.stats.get("paced", 0) + int(sel.sum())
        if self.rule is not None:   # goalkeeper rows: the built-in rule policy (its state advances every step)
            ra = self.rule.act(observation, roster)
            gk = np.asarray(roster["is_goalkeeper"], bool)[self.team * n:(self.team + 1) * n]
            for k in ("intent", "move", "force_to_ball", "launch", "spin"):
                val = np.asarray(ra[k])
                out[k][gk] = val[gk].astype(out[k].dtype)
        out = {k: np.nan_to_num(np.clip(val, -1.0, 1.0) if k != "intent" else val).astype(np.int32 if k == "intent" else F)
               for k, val in out.items()}
        self.stats["steps"] += 1
        self.stats["intent"] += np.bincount(out["intent"], minlength=6)
        kinds = ex["kk"][np.asarray(fw["active"][:n])]
        self.stats["kick_kind"] += np.bincount(np.where(kinds >= C.K, C.KICK_DRIBBLE, np.minimum(kinds, C.KICK_PASS0)), minlength=5)[:5]
        if self.stats_every and self.stats["steps"] % self.stats_every == 0:
            self._report()
        return out

    def _report(self):
        """MESSI_ENTRY_STATS=N: one line every N steps on stderr (intent counts in footballworld codes; kick kinds none/shoot/dribble/clear/pass)."""
        import json  # noqa: PLC0415
        rec = {"steps": int(self.stats["steps"]), "intent": self.stats["intent"].tolist(), "kick_kind": self.stats["kick_kind"].tolist()}
        try:
            import jax  # noqa: PLC0415
            ms = jax.devices()[0].memory_stats() or {}
            rec["jax_peak_bytes"] = int(ms.get("peak_bytes_in_use", 0))
        except Exception:  # noqa: BLE001
            pass
        print("ENTRY_STATS " + json.dumps(rec), file=sys.stderr, flush=True)

    def on_roster_change(self, observation, previous_roster, roster) -> None:
        self.tracker.set_roster(roster)
        if self.rule is not None:
            self.rule.on_roster_change(observation, previous_roster, roster)

    def on_tactics(self, tactics, roster) -> None:
        if self.rule is not None:
            self.rule.on_tactics(tactics, roster)
