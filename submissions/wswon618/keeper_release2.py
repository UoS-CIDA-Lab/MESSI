"""Keeper / goal-kick release v2: candidate passes for a learned choice (no rule policy at decision time).

Candidates for every roster slot (22): a ground pass to the teammate's moving target (same physics
executor as v1, ``tactics.ground_pass_controls``) and a lofted pass (fixed physical launch angle)
whose first bounce lands at that target. 44 candidates in total: [ground 0..21, lofted 22..43].
Per-candidate features (14): the 12 v1 features + lofted flag + flight/travel time.

Timing is not decided here: the caller overrides the kick only when our own network (keeper module
for GK_HOLD, field actor for a goal kick) has already chosen a kick intent.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.state import BallState
from footballworld.config.geometry import Ball
from footballworld.dynamics.ball import step_free_ball
from footballworld.policies import RulePolicyConfig
from footballworld.policies.rule_based.pass_model import ground_pass_lookup
from footballworld.policies.rule_based.tactics import ground_pass_controls, moving_receiver_target

TEAM_SIZE = 11
NUM_CAND = 44
NUM_FEATURES = 14
LOFT_RADIANS = 0.6  # physical launch angle of the lofted candidates (~34 deg)
LOFT_HEIGHTS = (0.11, 1.65)  # ball height on the ground (goal kick) / in the keeper's hands (GK_HOLD)


@functools.lru_cache(maxsize=4)
def lofted_lookup(dt, radius, physics, kick_max, theta=LOFT_RADIANS, samples=64, steps=700):
    """For each start height: (speed grid, first-bounce distance, flight time), by rolling the free-ball physics."""
    speeds = np.linspace(6.0, kick_max, samples).astype(np.float32)
    geometry = Ball(radius=radius)
    out = []
    for h0 in LOFT_HEIGHTS:
        def one(v):
            st = BallState(position=jnp.asarray([0.0, 0.0, h0], jnp.float32),
                           velocity=jnp.asarray([v * np.cos(theta), 0.0, v * np.sin(theta)], jnp.float32),
                           spin=jnp.zeros((3,), jnp.float32), live=jnp.asarray(True))

            def body(s, _):
                n = step_free_ball(s, dt=dt, geometry=geometry, physics=physics)
                return n, (n.position[0], n.position[2], n.velocity[2])
            _, (x, z, vz) = jax.lax.scan(body, st, None, length=steps)
            # first bounce: first step after the apex where the ball is back at ground height
            vz_prev = jnp.concatenate([jnp.asarray([v * np.sin(theta)], jnp.float32), vz[:-1]])
            bounce = ((vz_prev < -0.5) & (vz > vz_prev + 0.5)) | ((z <= radius + 1e-3) & (vz_prev < 0))
            i = jnp.argmax(bounce)
            return x[i], (i + 1).astype(jnp.float32) * dt
        d, t = jax.jit(jax.vmap(one), backend="cpu")(jnp.asarray(speeds))
        d, t = np.asarray(d), np.asarray(t)
        keep = np.concatenate([[True], d[1:] > np.maximum.accumulate(d)[:-1] + 1e-3])
        out.append((speeds[keep], d[keep], t[keep]))
    return out


def make_release2(env, config: RulePolicyConfig | None = None):
    config = config or RulePolicyConfig()
    lookup = ground_pass_lookup(float(env.timebase.dt_phys), float(env.ball.radius),
                                float(env.action_scale.kick_speed_max_mps), 7.0, env.ball_physics)
    scale = env.action_scale
    kick_max = float(scale.kick_speed_max_mps)
    loft = lofted_lookup(float(env.timebase.dt_phys), float(env.ball.radius), env.ball_physics, kick_max)
    loft = [tuple(jnp.asarray(a) for a in t) for t in loft]
    half_length = float(env.stadium.length) / 2.0
    half_width = float(env.stadium.width) / 2.0
    radius = float(env.ball.radius)

    def lofted(ball_xy, ball_z, targets, held):
        """Lofted controls to land at targets. held: GK_HOLD punt (launch floor uses the pelvis height)."""
        v_g, d_g, t_g = loft[0]
        v_h, d_h, t_h = loft[1]
        d = jnp.linalg.norm(targets - ball_xy, axis=-1)
        use_h = ball_z > 0.8
        v = jnp.where(use_h, jnp.interp(d, d_h, v_h), jnp.interp(d, d_g, v_g))
        tt = jnp.where(use_h, jnp.interp(d, d_h, t_h), jnp.interp(d, d_g, t_g))
        dmax = jnp.where(use_h, d_h[-1], d_g[-1])
        dmin = jnp.where(use_h, d_h[0], d_g[0])
        u = (targets - ball_xy) / jnp.maximum(d, 1e-3)[:, None]
        power = jnp.clip(v / kick_max, 0.0, 1.0)
        # launch encoding (inverse of contact._decode: launch = floor + unit * (max - floor))
        ref = jnp.maximum(scale.ground_launch_down_reference_height_m, radius + 1e-6)
        hf = jnp.where(held, 1.0, jnp.clip((ball_z - radius) / (ref - radius), 0.0, 1.0))
        floor = -(scale.ground_launch_down_max_radians + (scale.launch_max_radians - scale.ground_launch_down_max_radians) * hf)
        unit = jnp.clip((LOFT_RADIANS - floor) / (scale.launch_max_radians - floor), 0.0, 1.0)
        signed = 2.0 * unit - 1.0
        force = jax.vmap(linf_radial_encode)(u, power)
        ok = (d >= dmin) & (d <= dmax)
        return force, jnp.broadcast_to(signed, d.shape), ok, tt

    def release(row_obs, team, held):
        """row_obs: the kicker's SI observation row; team: 0/1; held: GK_HOLD (bool).
        Returns dict with [44, ...] target/force/launch/valid/feats."""
        me = row_obs.self_state
        players = row_obs.players
        pos = me.position[None, :] + players.relative_position
        vel = me.velocity[None, :] + players.relative_velocity
        ball = row_obs.ball.relative_state
        ball_xy = me.position + ball[0:2]
        ball_v = me.velocity + ball[3:5]
        ball_z = ball[2]
        slot_team = jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE
        on = players.on_pitch & ~players.sent_off
        mate = on & (slot_team == team) & (jnp.linalg.norm(players.relative_position, axis=-1) > 1e-3)
        opp = on & (slot_team != team)
        target = moving_receiver_target(ball_xy, pos, vel, mate, half_length=half_length, half_width=half_width,
                                        velocity_weight=config.pass_receiver_velocity_weight,
                                        lead_time_cap_s=config.pass_receiver_lead_time_cap_s,
                                        lead_distance_cap_m=config.pass_receiver_lead_distance_cap_m)

        def one(t):
            c = ground_pass_controls(ball_xy, t, ball_v, ball_height_m=ball_z,
                                     kick_speed_max_mps=scale.kick_speed_max_mps, ball_radius_m=env.ball.radius,
                                     launch_max_radians=scale.launch_max_radians,
                                     ground_launch_down_max_radians=scale.ground_launch_down_max_radians,
                                     ground_launch_down_reference_height_m=scale.ground_launch_down_reference_height_m,
                                     roll_speed_knots_mps=env.ball_physics.roll_v_knots,
                                     roll_deceleration_knots_mps2=env.ball_physics.roll_d_knots,
                                     distance_lookup_m=lookup.distance_m,
                                     launch_speed_lookup_mps=lookup.launch_speed_mps,
                                     travel_time_lookup_s=lookup.travel_time_s)
            return linf_radial_encode(c.direction, c.power), c.launch, c.reachable, c.arrival_time_s

        g_force, g_launch, g_ok, g_time = jax.vmap(one)(target)
        l_force, l_launch, l_ok, l_time = lofted(ball_xy, ball_z, target, held)

        def feats_for(tgt, flag, tt, ok):
            d = tgt - ball_xy
            dist = jnp.linalg.norm(d, axis=-1)
            u = d / jnp.maximum(dist, 1e-3)[:, None]
            opp_pos = jnp.where(opp[:, None], pos, 1e3)
            to_t = jnp.linalg.norm(opp_pos[None, :, :] - tgt[:, None, :], axis=-1)
            rel = opp_pos[None, :, :] - ball_xy[None, None, :]
            along = jnp.sum(rel * u[:, None, :], -1)
            perp = jnp.abs(rel[..., 0] * u[:, None, 1] - rel[..., 1] * u[:, None, 0])
            in_lane = (along > 0) & (along < dist[:, None])
            lane = jnp.min(jnp.where(in_lane, perp, 30.0), axis=-1)
            near_t = jnp.min(to_t, axis=-1)
            n_close = jnp.sum(to_t < 8.0, axis=-1)
            recv_free = jnp.min(jnp.linalg.norm(opp_pos[None, :, :] - pos[:, None, :], axis=-1), axis=-1)
            return jnp.stack([
                dist / 30.0, tgt[:, 0] / half_length, tgt[:, 1] / half_width, (tgt[:, 0] - ball_xy[0]) / 30.0,
                jnp.minimum(near_t, 30.0) / 10.0, jnp.minimum(lane, 30.0) / 5.0, n_close / 3.0,
                jnp.minimum(recv_free, 30.0) / 10.0, jnp.linalg.norm(vel, axis=-1) / 8.0, vel[:, 0] / 8.0,
                ok.astype(jnp.float32), jnp.abs(tgt[:, 1]) / half_width,
                jnp.full(dist.shape, flag, jnp.float32), jnp.minimum(tt, 6.0) / 3.0,
            ], -1), dist

        fg, dg = feats_for(target, 0.0, g_time, g_ok)
        fl, dl = feats_for(target, 1.0, l_time, l_ok)
        valid = jnp.concatenate([mate & g_ok & (dg > 3.0), mate & l_ok & (dl > 12.0)])
        return dict(target=jnp.concatenate([target, target]),
                    force=jnp.concatenate([g_force, l_force]),
                    launch=jnp.concatenate([g_launch, l_launch]),
                    valid=valid, feats=jnp.concatenate([fg, fl]))

    return release
