"""Student input features from the league's inputs only (Python code submission, MESSI hw).

The league gives a policy, per decision, its own team's eleven SI observer rows (``observe_all_si`` sliced to the
team, numpy dicts), the 22-slot SI roster (``roster_metadata_si``) and, through ``on_tactics``, the team's SI
tactical observation (``observe_player_tactics_si`` at the team's first slot). This module rebuilds from those exactly
what closed_loop feeds the student (spec observation -> spec_view window -> numeric / history / move-context features
+ intent hint), with the team always presented as team 0 (own slots first, own attack frame), as in training.

    feats = LeagueFeatures(plan="juego_de_posicion")
    feats.reset(team, observation, roster)
    feats.set_tactics(tactics)                  # from on_tactics (optional; kickoff shape otherwise)
    out = feats.step(observation, roster)       # x [11, 929], hint [11, 6], kick_x [11, 903], valid [11]
    feats.record_intents(intent)                # the intents actually played (history features)
"""

import numpy as np

from .clm_mdn import FEAT_DIM, NUM_DIM, TACTICS, features, history_features, numeric_features
from .move_model import move_context
from .spec_obs import spec_view

WINDOW = 302        # closed_loop.WINDOW: history caps are 100 / 300 frames
TEAM = 11


def from_numpy(template, data):
    """numpy dict -> NamedTuple shaped like ``template`` (inverse of footballworld.submission.to_numpy); leaves stay
    numpy (no per-leaf device transfer), cast to the template dtypes."""
    if hasattr(template, "_fields"):
        return type(template)(*(from_numpy(getattr(template, k), data[k]) for k in template._fields))
    return np.asarray(data, dtype=np.asarray(template).dtype)


def to_numpy(tree):
    if hasattr(tree, "_fields"):
        return {k: to_numpy(getattr(tree, k)) for k in tree._fields}
    return np.asarray(tree)


def _templates():
    """SI observation (11 rows), roster and tactics templates from one kickoff (types / dtypes only)."""
    import jax
    import jax.numpy as jnp
    from footballworld import FootballWorld
    try:                                   # MESSI hw (league environment): the contract sample has the exact types
        from footballworld.contest import contract_sample
        sample = contract_sample()
        return FootballWorld(), sample.observations[0], sample.roster, sample.tactics[0], None, None
    except ImportError:
        pass
    from .rule_tactics import build_kickoff
    from .spec_obs import management
    world = FootballWorld()
    rollout, _ = build_kickoff(world, 0, 0)
    mg = management(world, rollout)
    obs = jax.tree_util.tree_map(lambda x: x[:TEAM], world.observe_all_si(rollout))
    return world, obs, world.roster_metadata_si(rollout, mg), world.observe_player_tactics_si(rollout, mg, jnp.int32(0)), mg, rollout


def make_spec_fn(world):
    """jit: (11 SI rows, SI roster, SI tactics, team) -> team_spec-equivalent dict + hint, own slots first."""
    import jax
    import jax.numpy as jnp
    from footballworld.environment.action_availability import intent_availability_hint
    from footballworld.environment.normalization import (normalize_observation, normalize_player_tactics,
                                                         normalize_roster_metadata)
    from .spec_obs import relation

    ctx = world.normalization_context()

    def spec(rows, roster_si, tac_si, team):
        f32 = lambda x: jnp.asarray(x, jnp.float32)
        roster = normalize_roster_metadata(roster_si, ctx)
        team_id = jnp.asarray(roster.team_id, jnp.int32)
        own = team_id == team
        probe = jax.tree_util.tree_map(lambda x: x[0], rows)                 # the team's first slot
        active = jnp.asarray(probe.players.on_pitch, bool) & ~jnp.asarray(probe.players.sent_off, bool)
        cand = own & active
        obs_i = jnp.argmax(cand)                                             # global slot of the observer
        s = jax.tree_util.tree_map(lambda x: x[obs_i - team * TEAM], rows)
        n = normalize_observation(s, ctx)
        cand = cand & jnp.asarray(s.valid, bool)
        pos = (f32(s.self_state.position)[None] + f32(s.players.relative_position)) / jnp.array(
            [ctx.position_scale_x_m, ctx.position_scale_y_m], jnp.float32)
        vel = (f32(s.self_state.velocity)[None] + f32(s.players.relative_velocity)) / ctx.player_speed_scale_mps
        p = n.players
        cols = [p.facing_sin, p.facing_cos, p.stamina_long, p.stamina_short, p.challenge_recovery_substeps,
                p.contact_lock_substeps, p.aerial_recovery_substeps, p.possession_loss_lock_substeps, p.yellow_cards,
                p.on_pitch, p.sent_off, p.offside, p.possessor, p.restart_taker, p.release_taker, p.last_actor,
                p.contact_may_occur_this_frame]
        rcols = [roster.is_goalkeeper, roster.max_speed, roster.reach_height, roster.height, roster.ball_control,
                 roster.endurance_factor]
        entities = jnp.concatenate([pos, vel, jnp.stack([f32(c) for c in cols], -1), relation(team_id, team)[:, None],
                                    jnp.stack([f32(c) for c in rcols], -1)], -1)
        rb = f32(s.ball.relative_state)
        bpos = jnp.concatenate([f32(s.self_state.position) + rb[0:2], rb[2:3]]) / jnp.array(
            [ctx.ball_position_scale_x_m, ctx.ball_position_scale_y_m, ctx.ball_height_scale_m], jnp.float32)
        bvel = jnp.concatenate([f32(s.self_state.velocity) + rb[3:5], rb[5:6]]) / ctx.ball_speed_scale_mps
        ball = jnp.concatenate([bpos, bvel, rb[6:9] / ctx.ball_spin_scale_radps, f32(n.ball.live)[None]])
        lc, rs, rr, m, c = n.possession.last_contact, n.restart, n.restart_release, n.match, n.match.clock
        context = jnp.stack([
            relation(n.possession.previous_team, team), f32(n.possession.control_ticks),
            f32(lc.mechanism), f32(lc.intent), f32(lc.intent_source), f32(lc.outcome), f32(lc.restart_kind),
            f32(lc.law11_effect), f32(lc.kick_applied),
            f32(rs.kind), relation(rs.team, team), f32(rs.substeps_remaining), f32(rs.indirect),
            f32(rr.active), f32(rr.untouched), f32(rr.kind), f32(rr.indirect), f32(rr.law11_direct_exempt),
            f32(rr.release_mechanism),
            f32(m.control_tick), relation(m.offside_direct_exempt_team, team), relation(m.gk_handling_restricted_team, team),
            f32(c.period), f32(c.period_regulation_progress), f32(c.match_regulation_progress),
            f32(c.dead_ball_accrued_fraction), f32(c.added_time_active), f32(c.added_time_elapsed_fraction),
            f32(c.added_time_remaining_fraction), f32(c.period_dead_ball_counter), f32(c.added_time_elapsed_counter),
            f32(c.added_time_remaining_counter)])
        tac = normalize_player_tactics(tac_si, ctx)
        slots = jnp.nonzero(own, size=TEAM, fill_value=0)[0]
        tactics = jnp.concatenate([f32(tac.formation_anchor)[slots], f32(tac.formation_role)[slots, None]], -1)
        tactics_ctx = jnp.stack([f32(tac.formation_index), f32(tac.tactical_epoch), f32(tac.formation_changed_control_tick)])
        score = jnp.asarray(s.match.score, jnp.int32)
        score_index = jnp.clip(score[team] - score[1 - team], -3, 3) + 3
        perm = (jnp.arange(22) + team * TEAM) % 22                            # own slots first (team-0 presentation)
        hint = intent_availability_hint(rows, roster_si)                      # [11, 6] own observer rows
        return {"entities": entities[perm], "ball": ball, "context": context, "tactics": tactics,
                "tactics_ctx": tactics_ctx, "score_index": score_index}, hint

    return jax.jit(spec)


class LeagueFeatures:
    def __init__(self, plan="juego_de_posicion"):
        import jax
        import jax.numpy as jnp
        self.cpu = jax.devices("cpu")[0]
        with jax.default_device(self.cpu):
            self.world, self.t_obs, self.t_roster, self.t_tac, mg, rollout = _templates()
            self.t_obs, self.t_roster, self.t_tac = (jax.device_get(t) for t in (self.t_obs, self.t_roster, self.t_tac))
        self.default_tac = self.t_tac
        self.spec = make_spec_fn(self.world)
        self.plan = np.eye(5, dtype=np.float32)[TACTICS.index(plan)]
        self.jnp = jnp
        self.tac = None
        self.team = 0
        self.win = None

    def clone(self, plan=None):
        """A fresh feature state sharing the (expensive) templates and compiled spec function."""
        import copy
        c = copy.copy(self)
        if plan is not None:
            c.plan = np.eye(5, dtype=np.float32)[TACTICS.index(plan)]
        c.tac, c.win, c.team = None, None, 0
        return c

    def reset(self, team, observation, roster):
        self.team, self.win = int(team), None
        self.tac = None

    def set_tactics(self, tactics):
        self.tac = from_numpy(self.t_tac, tactics)

    def step(self, observation, roster):
        rows = from_numpy(self.t_obs, observation)
        roster_si = from_numpy(self.t_roster, roster)
        tac = self.tac if self.tac is not None else self.default_tac
        import jax
        with jax.default_device(self.cpu):               # small per-team graph: CPU, as in the league
            sp, hint = self.spec(rows, roster_si, tac, np.int32(self.team))
        sp = {k: np.asarray(v) for k, v in sp.items()}
        z = {f"spec_{k}": np.stack([sp[k], sp[k]])[None] for k in sp}      # [1, 2, ...]; index 1 is unused for team 0
        z["spec_score_index"] = z["spec_score_index"].astype(np.int8)
        rec = {k: v[0] for k, v in spec_view(z).items()}
        h22 = np.zeros((22, 6), bool); h22[:TEAM] = np.asarray(hint)
        rec["hint"] = h22
        rec["intent"] = np.zeros(22, np.int32)
        if self.win is None:
            self.win = {k: v[None] for k, v in rec.items()}
        else:
            self.win = {k: np.concatenate([self.win[k][-(WINDOW - 1):], v[None]]) for k, v in rec.items()}
        w = self.win
        f = len(w["tick"]) - 1
        F, J = np.full(TEAM, f), np.arange(TEAM)
        num = numeric_features(w, F, J)
        ctx = move_context(w, F, J)
        hist = history_features(w, F, J)
        hnt = w["hint"][-1][:TEAM].astype(np.float32)
        move_x = np.concatenate([num, np.tile(self.plan, (TEAM, 1)), hnt, ctx], -1).astype(np.float32)
        kick_x = np.concatenate([num, hist, hnt], -1).astype(np.float32)
        x = np.concatenate([move_x, hist], -1).astype(np.float32)
        valid = np.asarray(observation["valid"], bool)
        return {"x": x, "move_x": move_x, "kick_x": kick_x, "hint": w["hint"][-1][:TEAM].copy(), "valid": valid}

    def record_intents(self, intent):
        """The intents just played by the eleven own slots (history features read them next decision)."""
        if self.win is not None:
            self.win["intent"][-1][:TEAM] = np.asarray(intent, np.int32)
