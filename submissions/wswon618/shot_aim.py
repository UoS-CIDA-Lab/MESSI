"""Shot-execution candidates for a learned aim choice (no rule policy at decision time).

Timing (whether to shoot) is our network's; this module only lists alternative executions of a shot the
network already chose. Candidates: aim points on the opponent goal line at AIM_Y (7, posts at +-3.66 m)
x physical launch angles LAUNCH_RAD (4), full power, no spin -> NUM_AIM = 28.
LAUNCH_RAD provenance: free-ball rollouts at 34.76 m/s from 0.11 m (this session): 0.0 rad = ground drive,
0.10 / 0.17 / 0.24 rad reach roughly 0.3-0.6 / 1.0-1.8 / 2.0-2.4 m at 11-30 m, so the set spans low to
under-the-bar shots; the bandit learns which is good per situation.
Per-candidate features (NUM_AIM_FEATURES = 14), all in the shooter's attacking frame:
  0 ball x to goal line / 30, 1 ball y / 20, 2 dist to aim point / 30, 3 aim y / 3.66, 4 launch / 0.24,
  5 (aim y - keeper y) / 3.66, 6 keeper dist to goal line / 10, 7 keeper lateral offset from the shot line / 3,
  8 outfield opponents within 1.5 m of the shot line / 3, 9 nearest opponent to the ball / 10,
  10 ball height / 1, 11 goal opening angle (rad), 12 |aim y - ball y| / 30, 13 ball speed / 10.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action_mapping import linf_radial_encode

TEAM_SIZE = 11
AIM_Y = np.linspace(-3.1, 3.1, 7).astype(np.float32)
LAUNCH_RAD = np.asarray((0.0, 0.10, 0.17, 0.24), np.float32)
NUM_AIM = len(AIM_Y) * len(LAUNCH_RAD)
NUM_AIM_FEATURES = 14
CAND_SPECIFIC = (2, 3, 4, 5, 7, 8, 12)  # features that depend on the aim candidate (zeroed for the own shot)


def make_shot_aim(env):
    scale = env.action_scale
    hl = float(env.stadium.length) / 2.0
    radius = float(env.ball.radius)
    goal_half = float(env.stadium.goal_width) / 2.0 if hasattr(env.stadium, "goal_width") else 3.66
    aim_y = jnp.asarray(np.repeat(AIM_Y, len(LAUNCH_RAD)))
    theta = jnp.asarray(np.tile(LAUNCH_RAD, len(AIM_Y)))

    def shot_aim(row_obs, team, is_gk22):
        """row_obs: the shooter's SI observation row; team 0/1; is_gk22: [22] goalkeeper flags (slot order).
        Returns dict force [N,2], launch [N], feats [N,F]."""
        me = row_obs.self_state
        players = row_obs.players
        pos = me.position[None, :] + players.relative_position
        ball = row_obs.ball.relative_state
        ball_xy = me.position + ball[0:2]
        ball_z = ball[2]
        ball_v = jnp.linalg.norm(me.velocity + ball[3:5])
        slot_team = jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE
        on = players.on_pitch & ~players.sent_off
        opp = on & (slot_team != team)
        okeep = opp & is_gk22
        ofield = opp & ~is_gk22
        kp = jnp.sum(jnp.where(okeep[:, None], pos, 0.0), 0) / jnp.maximum(jnp.sum(okeep), 1)
        kp = jnp.where(jnp.any(okeep), kp, jnp.asarray([hl, 0.0]))

        tgt = jnp.stack([jnp.full_like(aim_y, hl), aim_y], -1)
        d = tgt - ball_xy
        dist = jnp.linalg.norm(d, axis=-1)
        u = d / jnp.maximum(dist, 1e-3)[:, None]
        # launch encoding (inverse of contact decode: launch = floor + unit * (max - floor))
        ref = jnp.maximum(scale.ground_launch_down_reference_height_m, radius + 1e-6)
        hf = jnp.clip((ball_z - radius) / (ref - radius), 0.0, 1.0)
        floor = -(scale.ground_launch_down_max_radians
                  + (scale.launch_max_radians - scale.ground_launch_down_max_radians) * hf)
        unit = jnp.clip((theta - floor) / (scale.launch_max_radians - floor), 0.0, 1.0)
        launch = 2.0 * unit - 1.0
        force = jax.vmap(linf_radial_encode)(u, jnp.ones_like(dist))

        def lane(p):
            rel = p[None, :] - ball_xy[None, :]
            along = jnp.sum(rel * u, -1)
            perp = jnp.abs(rel[:, 0] * u[:, 1] - rel[:, 1] * u[:, 0])
            return along, perp
        al_k, pp_k = lane(kp)
        al_o, pp_o = jax.vmap(lane)(jnp.where(ofield[:, None], pos, 1e3))  # [22, N]
        block = jnp.sum((al_o > 0.3) & (al_o < dist[None, :]) & (pp_o < 1.5), 0).astype(jnp.float32)
        near = jnp.min(jnp.where(opp, jnp.linalg.norm(pos - ball_xy[None, :], axis=-1), 1e3))
        up = jnp.asarray([hl, goal_half]) - ball_xy
        lo = jnp.asarray([hl, -goal_half]) - ball_xy
        opening = jnp.abs(jnp.arctan2(up[0] * lo[1] - up[1] * lo[0], jnp.sum(up * lo)))
        n = aim_y.shape[0]
        b = lambda x: jnp.broadcast_to(x, (n,))
        feats = jnp.stack([
            b((hl - ball_xy[0]) / 30.0), b(ball_xy[1] / 20.0), dist / 30.0, aim_y / 3.66, theta / 0.24,
            (aim_y - kp[1]) / 3.66, b((hl - kp[0]) / 10.0), jnp.clip(pp_k, 0.0, 6.0) / 3.0, block / 3.0,
            b(jnp.minimum(near, 30.0) / 10.0), b(ball_z), b(opening), jnp.abs(aim_y - ball_xy[1]) / 30.0,
            b(jnp.minimum(ball_v, 40.0) / 10.0)], -1)
        return dict(force=force, launch=launch, feats=feats)

    return shot_aim
