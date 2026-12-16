"""Keeper shot-response candidates for a learned save choice (no rule policy at decision time).

Shot detection (from our keeper's observation row, own attacking frame, our goal at x = -half_length): ball live,
not possessed by us, moving toward our goal line faster than 8 m/s, within 35 m of it, and its straight-line
projection crosses the goal line within +-4.2 m. While a shot is detected the keeper's move control (and only that;
its intent stays the keeper network's) is replaced by one of NUM_SAVE candidates: move at full speed toward a point
1 m in front of the goal line at y_cross + SAVE_OFFSETS (5), or toward a point ADVANCE_M out on the line from the
goal centre to the ball (narrow the angle), or stand still (6 + 1 = 7).
Per-candidate features (NUM_SAVE_FEATURES = 10): shot distance / 30, |ball y| / 20, ball speed / 30, y_cross / 3.66,
time to the goal line (s), keeper x from goal line / 5, keeper y - y_cross / 3.66, target y - y_cross / 3.66,
keeper distance to target / 5, candidate kind (0 lateral, 1 advance, 2 still).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action_mapping import linf_radial_encode

TEAM_SIZE = 11
SAVE_OFFSETS = np.asarray((-1.2, -0.6, 0.0, 0.6, 1.2), np.float32)
ADVANCE_M = 4.0
NUM_SAVE = len(SAVE_OFFSETS) + 2
NUM_SAVE_FEATURES = 10


def make_keeper_save(env):
    hl = float(env.stadium.length) / 2.0

    def save(row_obs, team, ball_live):
        me = row_obs.self_state
        players = row_obs.players
        ball = row_obs.ball.relative_state
        bxy = me.position + ball[0:2]
        bv = me.velocity + ball[3:5]
        mine = jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE == team
        ours_has = jnp.any(players.possessor & mine)
        dx = bxy[0] + hl
        t = dx / jnp.maximum(-bv[0], 1e-3)
        yc = bxy[1] + bv[1] * t
        shot = ball_live & ~ours_has & (bv[0] < -8.0) & (dx < 35.0) & (dx > 0.0) & (jnp.abs(yc) < 4.2)
        lat = jnp.stack([jnp.full_like(jnp.asarray(SAVE_OFFSETS), -hl + 1.0), yc + jnp.asarray(SAVE_OFFSETS)], -1)
        g = jnp.asarray([-hl, 0.0])
        u = (bxy - g) / jnp.maximum(jnp.linalg.norm(bxy - g), 1e-3)
        adv = (g + ADVANCE_M * u)[None]
        tg = jnp.concatenate([lat, adv, me.position[None]], 0)
        d = tg - me.position[None]
        dist = jnp.linalg.norm(d, axis=-1)
        move = jax.vmap(linf_radial_encode)(d / jnp.maximum(dist, 1e-3)[:, None], jnp.where(dist > 0.3, 1.0, 0.0))
        kind = jnp.asarray([0.0] * len(SAVE_OFFSETS) + [1.0, 2.0])
        n = tg.shape[0]
        b = lambda x: jnp.broadcast_to(x, (n,))
        feats = jnp.stack([b(jnp.hypot(dx, bxy[1]) / 30.0), b(jnp.abs(bxy[1]) / 20.0), b(jnp.linalg.norm(bv) / 30.0),
                           b(yc / 3.66), b(jnp.clip(t, 0.0, 5.0)), b((me.position[0] + hl) / 5.0),
                           b((me.position[1] - yc) / 3.66), (tg[:, 1] - yc) / 3.66, dist / 5.0, kind], -1)
        return dict(shot=shot, move=move, feats=feats)

    return save
