"""footballworld SI observation (one team's 11 rows) -> the training adapter's "view" (rllab.engine1011.Env1011._view).

The view holds the old soccerworld State fields that our observation, masks and kick machine read. Most are read
directly from the observation; a few need the previous step (who touched the ball this step, possession label,
possession age, role-position running mean), exactly as Env1011._view / soccerworld env.py compute them.

Frame: our attack frame = the footballworld observation frame (both axes turned for team 1, as in training).
Order: view index 0..10 = our players in MODEL slot order (perm_ours[k] = footballworld row of model slot k),
11..21 = opponents (perm_theirs). Team codes: 0 = us, 1 = them.

Time: training ran at 15 control steps/s with 90 physics substeps/s; footballworld runs at ``fps`` steps/s with
``sub_hz`` substeps/s. Counters are converted through seconds (marked [time] below).
"""
from __future__ import annotations

import numpy as np

from . import core as C

F = np.float32


class ViewTracker:
    def __init__(self, J, Z, team, perm_ours, perm_theirs, roster, *, fps=10.0, sub_hz=80.0, train_fps=15.0, train_sub_hz=90.0,
                 regulation_ticks=None):
        self.J, self.Z, self.team = J, Z, int(team)
        self.n = n = J["n"]
        self.N = 2 * n
        self.e = J["e_cfg"]
        self.fps, self.dec = float(fps), int(round(sub_hz / fps))
        self.step_scale = train_fps / fps                   # training control steps per footballworld step [time]
        self.sub_scale = train_sub_hz / sub_hz              # training substeps per footballworld substep [time]
        self.train_sub_per_step = train_sub_hz / fps        # training substeps per footballworld step [time]
        self.regulation_ticks = regulation_ticks
        # global footballworld slot of each view index
        ours = team * n + np.asarray(perm_ours)
        theirs = (1 - team) * n + np.asarray(perm_theirs)
        self.g = np.concatenate([ours, theirs]).astype(np.int64)
        self.inv = np.full(self.N, -1, np.int64)
        self.inv[self.g] = np.arange(self.N)
        self.set_roster(roster)
        self.formation_home = Z["formation_home"].astype(F)
        self.layout_index = np.asarray(J["layout_index_at_reset"], np.int32)
        self.prev = None      # previous view
        self.prev_fw = None   # previous footballworld facts (global order)
        self.restart_open_tick = 0
        self.prev_kind = None
        self.period = 1

    def set_roster(self, roster):
        g = self.g
        self.team_id = np.concatenate([np.zeros(self.n, np.int32), np.ones(self.n, np.int32)])
        self.attack_dir = np.where(self.team_id == 0, 1.0, -1.0).astype(F)
        self.vmax = np.asarray(roster["max_speed"], F)[g]
        self.player_ctrl = np.asarray(roster["ball_control"], F)[g]
        self.reach_z = np.asarray(roster["reach_height"], F)[g]
        self.height = np.asarray(roster["height"], F)[g]
        self.head_z = (self.height * 0.85).astype(F)          # soccerworld head_z = tall x 0.85 (engine1011: height = head_z / 0.85)
        self.endurance = np.asarray(roster["endurance_factor"], F)[g]
        self.gk = np.asarray(roster["is_goalkeeper"], bool)[g]

    def team_code(self, fw_team):
        """footballworld team id (0/1/-1) -> view code (0 us, 1 them, -1)."""
        fw_team = int(fw_team)
        return -1 if fw_team < 0 else (0 if fw_team == self.team else 1)

    def vidx(self, gslot):
        return -1 if gslot < 0 else int(self.inv[gslot])

    def facts(self, obs):
        """Footballworld facts in GLOBAL slot order, from the first valid observer row."""
        valid = np.asarray(obs["valid"], bool)
        r = int(np.argmax(valid)) if valid.any() else 0
        P, B = obs["players"], obs["ball"]
        sp, sv = np.asarray(obs["self_state"]["position"][r], F), np.asarray(obs["self_state"]["velocity"][r], F)
        pos = sp[None] + np.asarray(P["relative_position"][r], F)
        vel = sv[None] + np.asarray(P["relative_velocity"][r], F)
        rel = np.asarray(B["relative_state"][r], F)

        def first(flags):
            f = np.asarray(flags[r], bool)
            return int(np.argmax(f)) if f.any() else -1

        lc = obs["possession"]["last_contact"]
        clock = obs["match"]["clock"]
        return dict(
            pos=pos, vel=vel, fwd=np.stack([np.asarray(P["facing_cos"][r], F), np.asarray(P["facing_sin"][r], F)], -1),
            stamina_long=np.asarray(P["stamina_long"][r], F), stamina_short=np.asarray(P["stamina_short"][r], F),
            cool=np.asarray(P["challenge_recovery_substeps"][r], np.int64), lock=np.asarray(P["contact_lock_substeps"][r], np.int64),
            aerial=np.asarray(P["aerial_recovery_substeps"][r], np.int64), ploss=np.asarray(P["possession_loss_lock_substeps"][r], np.int64),
            yellow=np.asarray(P["yellow_cards"][r], np.int64), on_pitch=np.asarray(P["on_pitch"][r], bool),
            sent_off=np.asarray(P["sent_off"][r], bool), offside=np.asarray(P["offside"][r], bool),
            possessor=first(P["possessor"]), restart_taker=first(P["restart_taker"]), release_taker=first(P["release_taker"]),
            last_actor=first(P["last_actor"]), may_contact=np.asarray(P["contact_may_occur_this_frame"][r], bool),
            ball_pos=np.concatenate([sp + rel[0:2], rel[2:3]]).astype(F), ball_vel=np.concatenate([sv + rel[3:5], rel[5:6]]).astype(F),
            ball_spin=rel[6:9].astype(F), ball_live=bool(obs["ball"]["live"][r]),
            prev_team=int(obs["possession"]["previous_team"][r]), control_ticks=int(obs["possession"]["control_ticks"][r]),
            lc_mech=int(lc["mechanism"][r]), lc_intent=int(lc["intent"][r]), lc_outcome=int(lc["outcome"][r]),
            lc_rk=int(lc["restart_kind"][r]),
            r_kind=int(obs["restart"]["kind"][r]), r_team=int(obs["restart"]["team"][r]),
            r_sub=int(obs["restart"]["substeps_remaining"][r]), r_indirect=bool(obs["restart"]["indirect"][r]),
            rel_active=bool(obs["restart_release"]["active"][r]), rel_untouched=bool(obs["restart_release"]["untouched"][r]),
            rel_kind=int(obs["restart_release"]["kind"][r]), rel_indirect=bool(obs["restart_release"]["indirect"][r]),
            score=np.asarray(obs["match"]["score"][r], np.int64), tick=int(obs["match"]["control_tick"][r]),
            gk_restricted=int(obs["match"]["gk_handling_restricted_team"][r]),
            period=int(clock["period"][r]), period_ticks=int(clock["period_duration_ticks"][r]),
            match_elapsed=int(clock["match_regulation_elapsed_ticks"][r]),
        )

    def update(self, obs):
        """New view from this step's observation. Returns (view dict, footballworld facts dict in view order)."""
        f = self.facts(obs)
        g, n, N, e = self.g, self.n, self.N, self.e
        first = self.prev is None
        pf = self.prev_fw
        prev = self.prev
        active = f["on_pitch"][g] & ~f["sent_off"][g]
        held = f["r_kind"] == C.RK_GK_HOLD
        active_r = f["r_kind"] not in (C.RK_NONE, C.RK_GK_HOLD)        # messi: GK hold is no restart kind (held_ball_mask)
        keeper = self.vidx(f["restart_taker"]) if held else -1
        # restart opened tick (messi c.restart.opened_control_tick) [time]
        if f["r_kind"] != self.prev_kind:
            self.restart_open_tick = f["tick"] - (0 if self.prev_kind is None else 1)   # opened during the previous step (messi opened_control_tick)
            self.prev_kind = f["r_kind"]
        la = self.vidx(f["last_actor"])
        la_team = int(self.team_id[la]) if la >= 0 else -1
        # who touched the ball in this step (Env1011._view)
        lock1 = f["lock"][g]
        if first:
            touched = np.zeros(N, bool)
            changed = False
        else:
            lock0 = pf["lock"][g]
            locked = lock1 > np.maximum(lock0 - self.dec, 0)
            pla = self.vidx(pf["last_actor"])
            changed = (la >= 0) and ((la != pla) or (f["lc_mech"] != pf["lc_mech"]) or (f["lc_outcome"] != pf["lc_outcome"])
                                     or (f["lc_intent"] != pf["lc_intent"]) or (f["lc_rk"] != pf["lc_rk"]))
            released = pf["rel_active"] != f["rel_active"]
            is_last = np.arange(N) == la
            touched = locked | (is_last & (changed | (released and f["rel_active"])))
        code = C.touch_code(f["lc_mech"], f["lc_intent"], f["lc_outcome"], la)
        is_last = np.arange(N) == la
        touch = np.where(touched, np.where(is_last, code, np.where(lock1 > self.dec, C.TOUCH_PASS, C.TOUCH_DRIBBLE)), C.TOUCH_NONE)
        last_touched = bool(np.any(touched & is_last))
        loose = f["lc_outcome"] in (C.OUT_DEFLECTION, C.OUT_PARRY, C.OUT_MISCONTROL)
        pos_team = self.team_code(f["possessor"] // n) if f["possessor"] >= 0 else -1   # possessor global slot -> fw team -> view code
        prev_poss = prev["poss_team"] if prev is not None else self.team_code(f["r_team"])
        poss = pos_team if pos_team >= 0 else ((-1 if loose else la_team) if last_touched else prev_poss)
        if active_r:
            poss = self.team_code(f["r_team"])
        if prev is None:
            ltt, lta, ltc = self.team_code(f["r_team"]), -1, C.TOUCH_NONE
        else:
            ltt, lta, ltc = prev["last_touch_team"], prev["last_touch_actor"], prev["last_touch_code"]
        if last_touched:
            ltt, lta, ltc = la_team, la, code
        # restart timer in training substeps [time]
        kind = f["r_kind"]
        window = e["penalty_substeps"] if kind == C.RK_PENALTY else (e["gk_hold_substeps"] if kind == C.RK_GK_HOLD else e["restart_substeps"])
        since_sub = (f["control_ticks"] if held else (f["tick"] - self.restart_open_tick)) * self.train_sub_per_step
        rt = int(max(window - since_sub, 1)) if kind > 0 else 0
        if kind == C.RK_KICKOFF and f["tick"] == 0:
            rt = 1
        flags = f["offside"][g]
        pass_t = int(flags.any())
        pass_team = int(self.team_id[int(np.argmax(flags))]) if pass_t else -1
        rel_taker = self.vidx(f["release_taker"])
        waiting = f["rel_active"] and f["rel_untouched"]
        sp = waiting and f["rel_kind"] not in (C.RK_THROWIN, C.RK_GK_HOLD)
        th = waiting and f["rel_kind"] == C.RK_THROWIN
        rel_team = int(self.team_id[rel_taker]) if rel_taker >= 0 else -1
        if f["rel_active"] and f["rel_kind"] == C.RK_GK_HOLD and rel_team >= 0:
            hand = rel_team + C.GK_HANDLING_RELEASE_OFFSET
        elif f["rel_active"] and f["rel_kind"] == C.RK_THROWIN and rel_team >= 0:
            hand = rel_team
        else:
            hand = self.team_code(f["gk_restricted"])
        hand = hand if f["ball_live"] else -1
        if active_r:
            restart_team = self.team_code(f["r_team"])
        elif held and keeper >= 0:
            restart_team = int(self.team_id[keeper])
        else:
            restart_team = prev["restart_team"] if prev is not None else self.team_code(f["r_team"])
        cap = lambda x, m: np.minimum(np.rint(x * self.sub_scale), m).astype(F)  # noqa: E731  [time]
        # clock: training t in its control steps, scaled to the share of regulation played [time]
        reg = self.regulation_ticks or 2 * f["period_ticks"]
        t_eq = F(np.clip(f["match_elapsed"] / max(reg, 1), 0.0, 1.0) * self.J["game_duration"])
        if first:
            self.kickoff_team = self.team_code(f["r_team"])
        v = dict(
            team_id=self.team_id, attack_dir=self.attack_dir, player_pos=f["pos"][g], player_vel=f["vel"][g], body_fwd=f["fwd"][g],
            stamina_short=f["stamina_short"][g], stamina_long=f["stamina_long"][g], endurance_factor=self.endurance,
            cooldown=cap(f["cool"][g], e["cooldown_substeps"] + e["challenge_cooldown_extra"]),
            contact_lock_t=cap(f["lock"][g], e["contact_lock_substeps"]),
            aerial_recovery_t=cap(f["aerial"][g], e["aerial_attempt_lock_substeps"]),
            ctrl_lock_t=cap(f["ploss"][g], e["ctrl_lock_substeps"]),
            yellow_cards=f["yellow"][g].astype(F), offside_flag=flags, on_pitch=f["on_pitch"][g], sent_off=f["sent_off"][g],
            formation_home=self.formation_home, layout_index=self.layout_index,
            vmax=self.vmax, player_ctrl=self.player_ctrl, reach_z=self.reach_z, head_z=self.head_z,
            gk_indices=self.gk.astype(F),
            ball_pos=f["ball_pos"], ball_vel=f["ball_vel"], ball_spin=f["ball_spin"],
            ball_state=C.BALL_ALIVE if (f["ball_live"] or held) else C.BALL_DEAD,
            poss_team=int(poss), last_touch_team=int(ltt), last_touch_actor=int(lta), last_touch_code=int(ltc),
            gk_handling_restricted_team=int(hand), restart_team=int(restart_team), restart_t=rt, restart_kind=kind,
            pass_t=pass_t, pass_team=pass_team,
            pending_taker=keeper if held else (self.vidx(f["restart_taker"]) if active_r else -1),
            setpiece_taker=rel_taker if sp else -1, throw_taker=rel_taker if th else -1, touch=touch.astype(np.int32),
            score=np.array([f["score"][self.team], f["score"][1 - self.team]], np.int64),
            restart_indirect=bool(f["r_indirect"]) if active_r else bool(waiting and f["rel_indirect"]),
            t=t_eq, kickoff_team=self.kickoff_team,
        )
        # role-position running mean (soccerworld _accumulate_role_anchor), possession context, unattended ball
        if first:
            v["role_pos"] = self.Z["role_pos0"].astype(F).copy()
            v["role_pos_count"] = self.Z["role_pos_count0"].astype(F).copy()
            v["previous_poss_team"], v["possession_t"] = self.kickoff_team, 0.0   # Env1011.reset_state: previous_poss_team = kick-off team
        else:
            v["role_pos"], v["role_pos_count"] = prev["role_pos"], prev["role_pos_count"]
        live = (v["ball_state"] == C.BALL_ALIVE) and not (v["restart_t"] > 0)
        resting = np.linalg.norm(v["ball_vel"][:2]) <= e["possession_release_speed"]
        dist = np.linalg.norm(v["player_pos"] - v["ball_pos"][None, :2], axis=1)
        nearest = np.min(np.where(active, dist, np.inf))
        if live and resting and v["poss_team"] >= 0 and nearest > e["possession_release_radius"]:
            v["poss_team"] = -1
        if not first:
            sample = (v["ball_state"] == C.BALL_ALIVE) & active
            folded = v["player_pos"] * v["attack_dir"][:, None]
            cnt = np.where(sample, v["role_pos_count"] + 1.0, v["role_pos_count"]).astype(F)
            gain = np.where(sample, 1.0 / np.maximum(cnt, 1.0), 0.0).astype(F)
            v["role_pos"] = (v["role_pos"] + (folded - v["role_pos"]) * gain[:, None]).astype(F)
            v["role_pos_count"] = cnt
            ch = v["poss_team"] != prev["poss_team"]
            v["previous_poss_team"] = prev["poss_team"] if (ch and prev["poss_team"] >= 0) else prev["previous_poss_team"]
            v["possession_t"] = 0.0 if ch else min(prev["possession_t"] + self.step_scale, float(self.J["game_duration"]))   # [time]
        # half-time (Env1011.step_env_array halftime branch)
        if f["period"] != self.period and f["period"] == 2:
            self.period = 2
            v["last_touch_team"] = 1 - self.kickoff_team if self.kickoff_team >= 0 else -1
            v["last_touch_actor"], v["last_touch_code"], v["restart_t"] = -1, C.TOUCH_NONE, 1
            v["role_pos_count"] = np.zeros_like(v["role_pos_count"])
            v["touch"] = np.zeros_like(v["touch"])
        v["squad"] = {"subs_remaining": [1.0, 1.0], "sub_windows_used": [0.0, 0.0], "sub_window_open": [0.0, 0.0],
                      "bench_available": [0.0, 0.0], "bench_gk_available": [0.0, 0.0],
                      "layout_hold_elapsed": [float(np.clip(t_eq / self.J["game_duration"], 0.0, 1.0))] * 2}
        self.prev, self.prev_fw = v, f
        # footballworld facts for agency / intents, view order
        rt_ = self.vidx(f["restart_taker"])
        fw = dict(active=active, held=held, active_r=active_r, keeper=keeper, may=f["may_contact"][g], restart_taker=rt_,
                  possessor=self.vidx(f["possessor"]), ball_live=f["ball_live"], kind=kind, indirect=f["r_indirect"])
        return v, fw


def agency(v, fw, n):
    """Env1011.action_agency for our n rows with footballworld facts: (can kick now, kick forced, move not overridden).

    forced: the restart taker when footballworld opens the release gate in this frame (contact_may_occur_this_frame);
    the training adapter forced the kick at the same moment (restart countdown over, layout ready)."""
    idx = np.arange(2 * n)
    held = fw["held"]
    restart = fw["active_r"]
    alive = (v["ball_state"] == C.BALL_ALIVE) and not held
    des = idx == v["pending_taker"]
    forced = des & fw["active"] & fw["may"] & (restart or held)
    gated = ~(alive & (not restart) & fw["active"]) & ~forced
    move_forced = ~fw["active"]
    d = np.linalg.norm(v["player_pos"][:n] - v["ball_pos"][:2], axis=-1)
    can = (~gated[:n]) & ((d < C.R_NEAR) | forced[:n])
    return can, forced[:n], ~move_forced[:n]
