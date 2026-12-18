"""Goalkeeper hold safety (12/16, version 2).

What goes wrong (scripts/goal_trace.py and a 0.1 s step-through, base vs longball seed 501):
our goalkeeper catches a dropping ball, and the environment then makes him hold it. Nobody may
challenge a held ball, and the release is forced exactly `forced_release_delay_s` = 3 s after the
catch (rules/restart_timing.py; environment/transition.py turns his action into a contact at that
tick, and PASS is the only legal intent for a held ball). A ball-chasing opponent uses the 3 s to
stand 0.2-0.3 m from him. Any contact within 1.1 m at chest or head height has no speed limit, so the
opponent takes the released ball: once it bounced back into the keeper's hands, the next time the
opponent struck it and scored.

Remedies, switched by `params` (a float array, so experiments vary it as data):
  params[0] release_mode    1 = while holding, aim the forced release along the direction whose path
                            spends the least distance inside the reach (1.3 m) of nearby opponents and
                            then keeps furthest from the others, at full power (L-inf norm 1 = 34.76 m/s).
  params[1] evade           1 = while holding, move away from the nearest opponent (inside the box,
                            x in [-51.5, -37.5], |y| <= 18.5) instead of the rule policy's move. With
                            equal speed a chaser cannot close the gap fully, so the release has room.
  params[2] release_launch  signed launch for the release (held punt: elevation = launch radians;
                            1.0 = 57 degrees leaves head reach after about two physics steps).
  params[3] parry_radius    0 = off; > 0: when the rule policy would claim a moving ball with his hands
                            (intent CONTROL, ball not held, speed >= params[5]) while an opponent is
                            within this many metres, ask for CLEAR instead: a hand contact with CLEAR is
                            always a parry (dynamics/contest.py require_parry), so there is no hold.
                            A parry keeps the incoming speed and cannot turn the ball much more than
                            90 degrees (dynamics/contact.py parry_fraction), so it goes sideways and
                            up, toward the side away from the nearest opponent.
  params[4] parry_launch    signed launch for the parry.
  params[5] parry_min_speed m/s; slower balls are still caught.
Version 3 (12/17) adds switches for what the goal traces showed next (results/leak_hunt_2026-12-17):
against a ball-chasing team every goal we conceded (6 of 6) came seconds after an offside free kick
against us. With ten chasers around the ball the engine's normal restart layouts collide, so it uses
_free_kick_emergency_layout (rules/restart_positioning.py), which packs every movable player, our
goalkeeper too, 9-15 m from the ball, i.e. near halfway; the next ball toward our goal goes in.
  params[6] offside_guard   1 = a player latched offside (obs.players.offside, set at a teammate's touch;
                            rules/offside.py calls the offence only when a flagged player touches the
                            ball or wins a challenge) does not play the ball: any kick, control or
                            challenge intent becomes MOVE, and within 5 m of the ball he moves away from
                            it. Skipped while our team is exempt (direct restart receipt).
  params[7] keeper_recover  1 = a goalkeeper upfield of x = -30 who is not holding the ball and not within
                            4 m of it sprints back toward the goal (full speed).
  params[8] own_goal_guard  1 = while our goalkeeper is more than 8 m from the centre of our goal, a kick
                            by an outfield player whose line would cross our goal line within 7 m of the
                            centre goes toward the nearer touchline instead (same power).
  params[9] empty_net       1 = while the opponents' goalkeeper is more than 18 m from the centre of their
                            goal (or off the pitch), a kick by our player in open play or from our direct
                            restart, from x > -20, becomes a shot at the centre of their goal at full power.
  params[10] release_max_deg  largest release angle from straight upfield (default 80); a full-power
                            57-degree release wider than about 25 degrees lands beyond the touchline.
  params[11] empty_net_launch signed launch for the empty-net shot (ground ball: -1 = -0.21 rad,
                            0 = 0.40 rad, 1 = 1.0 rad; dynamics/contact.py).
  params[12] release_near_m  0 = the release override (params[0]) applies to every hold (version 2);
                            > 0: only while an opponent is within this distance, otherwise the rule
                            policy's own release (usually a pass to a teammate) stands.
  params[13] evade_near_m    the evade move (params[1]) applies while an opponent is within this
                            distance (version 2 used 25 m).
Version 4 (12/17) adds a path guard for the offsides CO still gave away (scripts/offside_scan.py, CO vs the
ball-chasing team, dev seeds 561-563): every one (6, 14 and 21 in three 30-minute games) was the ball hitting a
flagged player's body while his intent was MOVE. He had been flagged 2-7 s earlier, 20-40 m upfield, at a
teammate's touch; the ball then came his way, often straight at him, and the 5 m move-away above starts
about 0.3 s before the hit. The engine has no deliberate-play test for the offence (rules/offside.py).
  params[14] path_guard     1 = a flagged player (same conditions as params[6]) whose straight-line ball path
                            (ball speed >= 2 m/s, approaching) passes within params[15] m of him in the next
                            params[16] s steps away from where it will pass, at full speed (straight at him:
                            sideways, toward the middle of the pitch); otherwise, 5-15 m from the ball, the
                            part of his move toward the ball is removed.
  params[15] path_radius_m  miss distance that counts as a threat (default 3).
  params[16] path_horizon_s look-ahead (default 3; rolling friction ignored, so it errs toward stepping away).
  params[17] onside_drift   1 = a flagged player 5 m or more from the ball who is not stepping away keeps his
                            sideways move but runs back toward the offside line (the larger of the ball's x and
                            the second-last opponent's x, less 1 m), so the next touch by a teammate clears his flag.
Why the conditions: against the unmodified rule core (the "mirror"), REP (release + evade + parry on
every hold) lost 4-19 in five 90-minute games while base drew 4-6 (results/fix_line_2026-12-16/
stage2_mirror_team0.jsonl): a competent team does not camp beside the keeper, so overriding its pass
gives the ball away, and parrying every fast ball near an opponent hands out rebounds.
All inputs are the public observation (team frame: our goal at x = -52.5) and roster; pure JAX.
Version 1 (commit 02a6069) asked for CLEAR on the release, which is not legal for a held ball, used
87 % power, and stepped the keeper out toward the opponent; it changed nothing in the one game tried.
"""
import jax.numpy as jnp

INTENT_MOVE = 0
INTENT_CONTROL = 1
INTENT_PASS = 2
INTENT_SHOT = 3
INTENT_CLEAR = 4
RK_NONE = 0
RK_GK_HOLD = 8
REACH = 1.3
OFF = (0.0, 0.0, 1.0, 0.0, 0.5, 6.0, 0.0, 0.0, 0.0, 0.0, 80.0, -0.2, 0.0, 25.0, 0.0, 3.0, 3.0, 0.0)
_ANGLES_DEG = tuple(float(a) for a in range(-80, 81, 10))       # 0 = straight upfield, never toward our goal


def _dirs():
    a = jnp.deg2rad(jnp.asarray(_ANGLES_DEG, jnp.float32))
    return jnp.stack([jnp.cos(a), jnp.sin(a)], axis=-1)        # (K, 2)


def _linf(v):
    m = jnp.max(jnp.abs(v), axis=-1, keepdims=True)
    return v / jnp.maximum(m, 1e-6)


def choose_direction(rel_opp, valid_opp, max_deg=80.0):
    """rel_opp (rows, P, 2): opponents relative to the ball's start. Returns (rows, 2) unit directions.

    Opponents within 4 m: length of the ball's path inside their reach (smaller is better).
    Others: distance from the path less a quarter of how far along it they stand (the ball is about
    four times faster) less their reach (larger is better). Ties go to the more upfield direction."""
    dirs = _dirs()
    along = jnp.einsum("rpd,kd->rkp", rel_opp, dirs)                                    # (rows, K, P)
    cross = jnp.abs(rel_opp[:, None, :, 0] * dirs[None, :, None, 1] - rel_opp[:, None, :, 1] * dirs[None, :, None, 0])
    dist = jnp.linalg.norm(rel_opp, axis=-1)[:, None, :]
    half = jnp.sqrt(jnp.maximum(REACH ** 2 - cross ** 2, 0.0))
    exposure = jnp.where(cross < REACH, jnp.maximum(along + half, 0.0) - jnp.maximum(along - half, 0.0), 0.0)
    near = valid_opp[:, None, :] & (dist < 4.0)
    far = valid_opp[:, None, :] & (dist >= 4.0) & (dist < 45.0) & (along > 0.0)
    margin = jnp.where(far, cross - 0.25 * along - REACH, 99.0)
    angles = jnp.abs(jnp.asarray(_ANGLES_DEG, jnp.float32))
    score = (-3.0 * jnp.sum(jnp.where(near, exposure, 0.0), axis=-1)
             + jnp.minimum(jnp.min(margin, axis=-1), 6.0) - 0.005 * angles[None, :]
             - 1000.0 * (angles[None, :] > max_deg + 1e-3))
    return dirs[jnp.argmax(score, axis=-1)]


def apply(obs, roster, action, params):
    """obs: one team's eleven SI observation rows; action: IntentAction for those rows."""
    params = jnp.asarray(params, jnp.float32)
    if params.shape[0] < len(OFF):                       # packages built with the 6-value version 2
        params = jnp.concatenate([params, jnp.asarray(OFF[params.shape[0]:], jnp.float32)])
    release_mode, evade, release_launch, parry_radius, parry_launch, parry_min_speed = (params[i] for i in range(6))
    offside_guard, keeper_recover, own_goal_guard, empty_net, release_max_deg, empty_net_launch = (
        params[i] for i in range(6, 12))
    release_near, evade_near = params[12], params[13]
    path_guard, path_radius, path_horizon, onside_drift = params[14], params[15], params[16], params[17]
    n = obs.valid.shape[0]
    rows = jnp.arange(n)
    me = jnp.asarray(obs.self_state.player_index).astype(jnp.int32)
    valid = jnp.asarray(obs.valid).astype(bool)
    is_gk = jnp.asarray(roster.is_goalkeeper).astype(bool)[me] & valid
    taker = jnp.asarray(obs.players.restart_taker).astype(bool)[rows, me]
    kind = jnp.asarray(obs.restart.kind)
    holding = is_gk & taker & (kind == RK_GK_HOLD)

    team_id = jnp.asarray(roster.team_id).astype(jnp.int32)
    other = team_id[None, :] != team_id[me][:, None]                                    # (rows, P)
    present = jnp.asarray(obs.players.on_pitch).astype(bool) & ~jnp.asarray(obs.players.sent_off).astype(bool)
    rel = jnp.asarray(obs.players.relative_position, jnp.float32)                        # (rows, P, 2)
    valid_opp = other & present
    d_opp = jnp.where(valid_opp, jnp.linalg.norm(rel, axis=-1), jnp.inf)
    nearest = jnp.min(d_opp, axis=1)
    near_vec = rel[rows, jnp.argmin(d_opp, axis=1)]                                      # toward the nearest
    pos = jnp.asarray(obs.self_state.position, jnp.float32)

    # Hold: release direction and evasive movement.
    release = holding & (release_mode > 0.5) & ((release_near <= 0.0) | (nearest < release_near))
    release_dir = _linf(choose_direction(rel, valid_opp, release_max_deg))
    away = -near_vec / jnp.maximum(jnp.linalg.norm(near_vec, axis=-1, keepdims=True), 1e-6)
    target = pos + 8.0 * away
    target = jnp.stack([jnp.clip(target[:, 0], -51.5, -37.5), jnp.clip(target[:, 1], -18.5, 18.5)], axis=-1)
    step = target - pos
    evade_move = jnp.where(jnp.linalg.norm(step, axis=-1, keepdims=True) > 0.3, _linf(step), 0.0)
    do_evade = holding & (evade > 0.5) & (nearest < evade_near)

    # Claim: parry sideways and up instead of catching.
    ball = jnp.asarray(obs.ball.relative_state, jnp.float32)
    own_v = jnp.concatenate([jnp.asarray(obs.self_state.velocity, jnp.float32), jnp.zeros((n, 1), jnp.float32)], axis=-1)
    ball_speed = jnp.linalg.norm(ball[:, 3:6] + own_v, axis=-1)
    in_box = (pos[:, 0] <= -52.5 + 16.5) & (jnp.abs(pos[:, 1]) <= 20.16)
    claim = is_gk & (kind == RK_NONE) & in_box & (action.intent == INTENT_CONTROL)
    parry = claim & (parry_radius > 0.0) & (nearest < parry_radius) & (ball_speed >= parry_min_speed)
    side = jnp.where(jnp.abs(near_vec[:, 1]) > 0.5, -jnp.sign(near_vec[:, 1]), jnp.where(pos[:, 1] >= 0.0, 1.0, -1.0))
    parry_dir = _linf(jnp.stack([jnp.full_like(side, 0.3), 0.95 * side], axis=-1))

    intent = jnp.where(release, INTENT_PASS, jnp.where(parry, INTENT_CLEAR, action.intent))
    launch = jnp.where(release, release_launch, jnp.where(parry, parry_launch, action.launch))
    force = jnp.where(release[:, None], release_dir, jnp.where(parry[:, None], parry_dir, action.force_to_ball))
    move = jnp.where(do_evade[:, None], evade_move, action.move)

    # Version 3. Shared geometry: ball and both goalkeepers in absolute team-frame coordinates.
    ball_abs = pos + ball[:, :2]
    ball_dist = jnp.linalg.norm(ball[:, :2], axis=-1)
    gk_all = jnp.asarray(roster.is_goalkeeper).astype(bool)[None, :]
    def keeper(mask):
        m = mask & gk_all & present
        found = jnp.any(m, axis=1)
        rel_k = jnp.sum(jnp.where(m[..., None], rel, 0.0), axis=1)
        return found, pos + rel_k
    ours_found, ours_gk = keeper(~other)
    theirs_found, theirs_gk = keeper(other)
    own_goal = jnp.asarray([-52.5, 0.0], jnp.float32)
    their_goal = jnp.asarray([52.5, 0.0], jnp.float32)
    our_gk_off = (~ours_found) | (jnp.linalg.norm(ours_gk - own_goal, axis=-1) > 8.0)
    their_gk_off = (~theirs_found) | (jnp.linalg.norm(theirs_gk - their_goal, axis=-1) > 18.0)
    kicking = (intent == INTENT_PASS) | (intent == INTENT_SHOT) | (intent == INTENT_CLEAR)
    live = jnp.asarray(obs.ball.live).astype(bool)
    restart_team = jnp.asarray(obs.restart.team).astype(jnp.int32)
    indirect = jnp.asarray(obs.restart.indirect).astype(bool)
    our_team = team_id[me]
    power = jnp.max(jnp.abs(force), axis=-1)

    # Empty net: their keeper is far from goal (e.g. packed upfield by the emergency layout).
    our_direct_restart = (kind != RK_NONE) & (kind != RK_GK_HOLD) & (restart_team == our_team) & (~indirect)
    open_play = (kind == RK_NONE) & live
    shoot = ((empty_net > 0.5) & valid & ~is_gk & kicking & their_gk_off & (ball_abs[:, 0] > -20.0)
             & (open_play | our_direct_restart))
    shot_dir = _linf(their_goal[None, :] - ball_abs)
    intent = jnp.where(shoot, INTENT_SHOT, intent)
    force = jnp.where(shoot[:, None], shot_dir, force)
    launch = jnp.where(shoot, empty_net_launch, launch)

    # Own-goal guard: no kick along a line into our goal mouth while our keeper is away from it.
    d = force / jnp.maximum(jnp.linalg.norm(force, axis=-1, keepdims=True), 1e-6)
    t_hit = (-52.5 - ball_abs[:, 0]) / jnp.where(d[:, 0] < -1e-3, d[:, 0], -1e-3)
    y_hit = ball_abs[:, 1] + t_hit * d[:, 1]
    toward_goal = (d[:, 0] < -1e-3) & (jnp.abs(y_hit) < 7.0) & (t_hit < 90.0)
    guard = (own_goal_guard > 0.5) & valid & ~is_gk & kicking & toward_goal & our_gk_off & ~shoot
    side_y = jnp.where(ball_abs[:, 1] >= 0.0, 1.0, -1.0)
    safe_dir = _linf(jnp.stack([jnp.full_like(side_y, 0.25), side_y], axis=-1))
    force = jnp.where(guard[:, None], power[:, None] * safe_dir, force)

    # Offside guard: a latched-offside player does not touch the ball.
    flagged = jnp.asarray(obs.players.offside).astype(bool)[rows, me]
    exempt = jnp.asarray(obs.match.offside_direct_exempt_team).astype(jnp.int32) == our_team
    stay_off = (offside_guard > 0.5) & valid & ~is_gk & flagged & ~exempt
    away_ball = _linf(-ball[:, :2] / jnp.maximum(ball_dist[:, None], 1e-6))
    intent = jnp.where(stay_off & (intent != INTENT_MOVE), INTENT_MOVE, intent)
    move = jnp.where((stay_off & (ball_dist < 5.0))[:, None], away_ball, move)

    # Version 4. Path guard: a flagged player keeps out of the ball's coming path, and does not close in on it.
    rb = ball[:, :2]                                                                     # ball relative to me
    bvel = ball[:, 3:5] + jnp.asarray(obs.self_state.velocity, jnp.float32)              # ball velocity (team frame)
    vv = jnp.sum(bvel * bvel, axis=-1)
    bspeed = jnp.sqrt(vv)
    t_star = jnp.clip(-jnp.sum(rb * bvel, axis=-1) / jnp.maximum(vv, 1e-6), 0.0, path_horizon)
    miss = rb + bvel * t_star[:, None]                                                   # where it passes, relative to me
    miss_d = jnp.linalg.norm(miss, axis=-1)
    threatened = (stay_off & (path_guard > 0.5) & (bspeed >= 2.0) & (t_star > 0.0) & (miss_d < path_radius))
    perp = jnp.stack([-bvel[:, 1], bvel[:, 0]], axis=-1) / jnp.maximum(bspeed[:, None], 1e-6)
    centre_side = jnp.where(perp[:, 1] * -pos[:, 1] >= 0.0, 1.0, -1.0)
    side = jnp.where((miss_d > 0.3)[:, None], -miss / jnp.maximum(miss_d[:, None], 1e-6), perp * centre_side[:, None])
    move = jnp.where(threatened[:, None], _linf(side), move)
    u = rb / jnp.maximum(ball_dist[:, None], 1e-6)
    toward = jnp.sum(move * u, axis=-1)
    no_approach = (stay_off & (path_guard > 0.5) & ~threatened & (ball_dist >= 5.0) & (ball_dist < 15.0) & (toward > 0.0))
    move = jnp.where(no_approach[:, None], move - toward[:, None] * u, move)

    # Version 4. Onside drift: a flagged player runs back behind the offside line.
    opp_x = jnp.where(valid_opp, pos[:, 0:1] + rel[..., 0], -jnp.inf)                    # (rows, P)
    second_last = jnp.sort(opp_x, axis=1)[:, -2]
    line = jnp.maximum(ball_abs[:, 0], second_last) - 1.0
    drift = stay_off & (onside_drift > 0.5) & ~threatened & (ball_dist >= 5.0) & (pos[:, 0] > line)
    drift_move = _linf(jnp.stack([jnp.full((n,), -1.0, jnp.float32), jnp.clip(move[:, 1], -1.0, 1.0)], axis=-1))
    move = jnp.where(drift[:, None], drift_move, move)

    # Keeper recovery: sprint home when far upfield (e.g. after the emergency restart layout).
    home = jnp.stack([jnp.full((n,), -50.0, jnp.float32), jnp.clip(0.15 * ball_abs[:, 1], -3.0, 3.0)], axis=-1)
    recover = (keeper_recover > 0.5) & is_gk & ~holding & (pos[:, 0] > -30.0) & (ball_dist > 4.0)
    move = jnp.where(recover[:, None], _linf(home - pos), move)
    return action._replace(
        intent=intent.astype(action.intent.dtype),
        force_to_ball=force.astype(action.force_to_ball.dtype),
        launch=launch.astype(action.launch.dtype),
        move=move.astype(action.move.dtype),
    )
