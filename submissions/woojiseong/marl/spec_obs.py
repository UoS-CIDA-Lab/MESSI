"""Actor observation exactly as specified by Markov_observe.yaml (version 2, MESSI hw 4cefc56).

Per team and control step (shared by the team's players), built only from public inputs: the SI and normalized player
observations of one valid observer of that team, the normalized roster and the team's own tactical observation.

    entities [22, 28]  global slot order: position(2) velocity(2) facing_sin facing_cos stamina_long stamina_short
                       challenge_recovery contact_lock aerial_recovery possession_loss_lock yellow_cards on_pitch
                       sent_off offside possessor restart_taker release_taker last_actor contact_may_occur
                       team_relation is_goalkeeper max_speed reach_height height ball_control endurance_factor
    ball     [10]      position(x, y, z) velocity(vx, vy, vz) spin(3) live
    context  [32]      public context without the exact score; team codes -> none 0 / own +1 / opponent -1
    tactics  [11, 3]   own fixed slots: formation_anchor(2) formation_role
    tactics_ctx [3]    formation_index tactical_epoch formation_changed_control_tick
    score_index        clip(own - opponent, -3, 3) + 3   (vocabulary 7)

Per player (derived from the above, in metres before scaling): ball delta / velocity delta / distance, ball-distance
rank among active teammates (sort key (distance, slot), inactive -> 11).

Coordinates: the SI public observation is already in the selected team's attack frame (pitch centre origin, +x =
attack), absolute = self + relative; no extra attack-direction multiplication.
"""

try:                       # the policy (torch) environment has no JAX; only the numpy half is used there
    import jax
    import jax.numpy as jnp
except ImportError:
    jax = jnp = None

ENTITY_W, BALL_W, CONTEXT_W, TACTIC_W, TACTIC_CTX_W = 28, 10, 32, 3, 3
TEAM_SLOTS = 11


def relation(code, team):
    """Team code (-1 none / 0 / 1) -> 0 none, +1 own, -1 opponent."""
    code = jnp.asarray(code, jnp.int32)
    return jnp.where(code < 0, 0.0, jnp.where(code == team, 1.0, -1.0)).astype(jnp.float32)


def management(world, rollout):
    """Benchless manager state: layout zero = the authored kickoff shape (no environment setting is changed)."""
    return world.initialize_management(rollout, (), ()).state


def team_spec(world, rollout, mgmt, team):
    """Shared spec features of one team (jit/vmap friendly)."""
    ctx = world.normalization_context()
    roster = world.roster_metadata(rollout)
    team_id = jnp.asarray(roster.team_id, jnp.int32)
    own = team_id == team
    # Representative observer: first active slot of this team (validated with the roster). The activity flags are
    # read from the public view of the team's first slot; only one observer view per team is then built.
    first = jnp.argmax(own)
    probe = world.observe_si(rollout, first)
    active = jnp.asarray(probe.players.on_pitch, bool) & ~jnp.asarray(probe.players.sent_off, bool)
    cand = own & active
    obs_i = jnp.argmax(cand)
    s = world.observe_si(rollout, obs_i)
    n = world.observe(rollout, obs_i)
    cand = cand & jnp.asarray(s.valid, bool)
    f32 = lambda x: jnp.asarray(x, jnp.float32)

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

    tac = world.observe_player_tactics(rollout, mgmt, obs_i)
    slots = jnp.nonzero(own, size=TEAM_SLOTS, fill_value=0)[0]           # own fixed slots, global order
    tactics = jnp.concatenate([f32(tac.formation_anchor)[slots], f32(tac.formation_role)[slots, None]], -1)
    tactics_ctx = jnp.stack([f32(tac.formation_index), f32(tac.tactical_epoch),
                             f32(tac.formation_changed_control_tick)])
    score = jnp.asarray(s.match.score, jnp.int32)
    score_index = jnp.clip(score[team] - score[1 - team], -3, 3) + 3

    # Per-player geometry in metres (own slots), then rank among active teammates.
    sc = jnp.array([ctx.position_scale_x_m, ctx.position_scale_y_m], jnp.float32)
    me = pos[slots] * sc
    bxy = bpos[:2] * jnp.array([ctx.ball_position_scale_x_m, ctx.ball_position_scale_y_m], jnp.float32)
    bv = bvel[:2] * ctx.ball_speed_scale_mps
    delta = bxy[None] - me
    dvel = bv[None] - vel[slots] * ctx.player_speed_scale_mps
    dist = jnp.linalg.norm(delta, axis=-1)
    act = active[slots]
    key = jnp.where(act, dist, jnp.inf)
    smaller = (key[None, :] < key[:, None]) | ((key[None, :] == key[:, None]) & (jnp.arange(TEAM_SLOTS)[None] < jnp.arange(TEAM_SLOTS)[:, None]))
    rank = jnp.where(act, (smaller & act[None]).sum(-1), TEAM_SLOTS)
    return {"entities": entities, "ball": ball, "context": context, "tactics": tactics, "tactics_ctx": tactics_ctx,
            "score_index": score_index, "slots": slots, "ball_delta_m": delta, "ball_dvel_mps": dvel,
            "ball_dist_m": dist, "ball_rank": rank, "observer": obs_i, "valid": cand.any()}


def all_teams(world, rollout, mgmt):
    """Both teams stacked on a leading axis."""
    a, b = team_spec(world, rollout, mgmt, 0), team_spec(world, rollout, mgmt, 1)
    return jax.tree_util.tree_map(lambda x, y: jnp.stack([x, y]), a, b)


def flat_shared(t):
    """[.., 694 + 1] raw team-shared vector: entities, ball, context, tactics, tactics context, score index."""
    lead = t["ball"].shape[:-1]
    return jnp.concatenate([t["entities"].reshape(*lead, -1), t["ball"], t["context"], t["tactics"].reshape(*lead, -1),
                            t["tactics_ctx"], jnp.asarray(t["score_index"], jnp.float32)[..., None]], -1)


# ---------------------------------------------------------------- numpy side (traces / closed loop host)

import numpy as np

POS_SCALE = np.array([52.5, 34.0], np.float32)
PLAYER_SPEED = 11.0
BALL_POS_SCALE = np.array([52.61, 34.11, 74.43834607543323], np.float32)
BALL_SPEED = 38.21623149919416
COUNTER_SCALE = 4194304
SPEC_KEYS = ("spec_entities", "spec_ball", "spec_context", "spec_tactics", "spec_tactics_ctx", "spec_score_index")
# entity columns
E_POS, E_VEL, E_ON, E_OFF, E_POSSESSOR, E_LAST_ACTOR, E_REL, E_GK = slice(0, 2), slice(2, 4), 13, 14, 16, 19, 21, 22
# context columns
C_CTRL_TICKS, C_RESTART_KIND, C_RESTART_TEAM, C_TICK, C_PERIOD = 1, 9, 10, 19, 22
ROLE_NAMES = ("goalkeeper", "centre back", "full back", "centre midfielder", "wide midfielder", "centre forward",
              "wide forward")
SPEC_DIM = 22 * 28 + 10 + 32 + 11 * 3 + 3 + 7 + 28 + 3 + 5 + 12        # 749 per player
SPEC_SELF_GK = 22 * 28 + 10 + 32 + 11 * 3 + 3 + 7 + E_GK                # is_goalkeeper of the player inside the block


def spec_view(z):
    """Trace-style arrays rebuilt ONLY from the spec observation (team-0 attack frame used as the common frame,
    so direction = (+1, -1)). Exact scores are not public to the actor: `score_index` [T, 2] replaces `score`."""
    e = np.asarray(z["spec_entities"], np.float32)       # [T, 2, 22, 28]
    b = np.asarray(z["spec_ball"], np.float32)           # [T, 2, 10]
    c = np.asarray(z["spec_context"], np.float32)        # [T, 2, 32]
    T = len(e)
    e0 = e[:, 0]
    poss_flag = e0[..., E_POSSESSOR] > 0.5
    possessor = np.where(poss_flag.any(-1), poss_flag.argmax(-1), -1)
    last = e0[..., E_LAST_ACTOR] > 0.5
    contact = np.where(last.any(-1), last.argmax(-1), -1)
    team_of = lambda p: np.where(p >= 0, p // 11, -1)
    rel_t = c[:, 0, C_RESTART_TEAM]                     # team-0 relation: +1 team 0, -1 team 1, 0 none
    return {
        "direction": np.tile(np.array([1.0, -1.0], np.float32), (T, 1)),
        "players": e0[..., E_POS] * POS_SCALE, "player_velocity": e0[..., E_VEL] * PLAYER_SPEED,
        "on_pitch": (e0[..., E_ON] > 0.5) & ~(e0[..., E_OFF] > 0.5),
        "ball": b[:, 0, 0:3] * BALL_POS_SCALE, "ball_velocity": b[:, 0, 3:6] * BALL_SPEED, "live": b[:, 0, 9] > 0.5,
        "possessor": possessor, "possession_team": team_of(possessor),   # MESSI: -1 while the ball is loose
        "contact_actor": contact, "restart": np.rint(c[:, 0, C_RESTART_KIND]).astype(np.int64),
        "restart_team": np.where(rel_t > 0.5, 0, np.where(rel_t < -0.5, 1, -1)),
        "control_ticks": np.rint(c[:, 0, C_CTRL_TICKS] * COUNTER_SCALE).astype(np.int64),
        "tick": np.rint(c[:, 0, C_TICK] * COUNTER_SCALE).astype(np.int64),
        "half_end": np.where(np.rint(c[:, 0, C_PERIOD]) >= 2, 0, -1),
        "score_index": np.asarray(z["spec_score_index"], np.int64),
        **{k: np.asarray(z[k]) for k in SPEC_KEYS},
    }


TEXT_DROP = ("spec_entities", "spec_ball", "spec_context")   # not read by the text prompt (saves ~150 MB / match)


def load_trace(path, extra=(), text_only=False):
    """spec_view of a trace plus label keys (intent, action, hint, plans, rs_*, ...)."""
    with np.load(path) as z:
        t = spec_view(z)
        if text_only:
            for k in TEXT_DROP:
                t.pop(k)
        for k in extra:
            if k in z.files:
                t[k] = z[k]
    return t


def spec_block(t, f, j):
    """[n, SPEC_DIM] spec actor input of player j at frame f: the team-shared raw vector (score as a 7-way one-hot)
    plus the individual features (own entity, own tactical entity, ball delta / velocity delta / distance, rank)."""
    f, j = np.asarray(f), np.asarray(j)
    n, team = len(f), j // 11
    e = t["spec_entities"][f, team].astype(np.float32)               # [n, 22, 28]
    tac = t["spec_tactics"][f, team].astype(np.float32)              # [n, 11, 3]
    ball = t["spec_ball"][f, team].astype(np.float32)
    score = np.eye(7, dtype=np.float32)[t["spec_score_index"][f, team].astype(np.int64)]
    row = np.arange(n)
    me = e[row, j]
    pos = e[..., E_POS] * POS_SCALE
    vel = e[..., E_VEL] * PLAYER_SPEED
    bxy, bv = ball[:, 0:2] * BALL_POS_SCALE[:2], ball[:, 3:5] * BALL_SPEED
    delta = bxy - pos[row, j]
    dvel = bv - vel[row, j]
    dist = np.linalg.norm(delta, axis=-1)
    own = (np.arange(22)[None] // 11 == team[:, None])
    act = own & (e[..., E_ON] > 0.5) & ~(e[..., E_OFF] > 0.5)
    d_all = np.linalg.norm(pos - bxy[:, None], axis=-1)
    key = np.where(act, d_all, np.inf)
    kj = key[row, j][:, None]
    smaller = act & ((key < kj) | ((key == kj) & (np.arange(22)[None] < j[:, None])))
    rank = np.where(act[row, j], smaller.sum(-1), 11)
    geo = np.stack([delta[:, 0] / POS_SCALE[0], delta[:, 1] / POS_SCALE[1], dvel[:, 0] / PLAYER_SPEED,
                    dvel[:, 1] / PLAYER_SPEED, dist / POS_SCALE[0]], -1)
    return np.concatenate([e.reshape(n, -1), ball, t["spec_context"][f, team].astype(np.float32), tac.reshape(n, -1),
                           t["spec_tactics_ctx"][f, team].astype(np.float32), score, me, tac[row, j % 11], geo,
                           np.eye(12, dtype=np.float32)[rank]], -1).astype(np.float32)


def own_role(t, f, j):
    """Formation role code of player j (own tactical observation)."""
    return np.rint(t["spec_tactics"][f, j // 11, j % 11, 2]).astype(np.int64)
