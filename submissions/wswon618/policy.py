"""MESSI league entry: shared 11-player neural actor + learned keeper module + two learned decision modules.

No built-in rule policy is used at decision time.
* Actor: AWR (off-policy RL) fine-tune of the BC/AggreVaTe actor; keeper rows use the DAgger keeper module.
* Shot gate (learned critic): when the ball carrier's actor chooses SHOT, a Q-network on the actor's hidden
  vector compares "shoot now" with "keep the ball" (P(score in 10 s) - P(concede in 10 s)); if keeping is
  better, the actor's best non-shot intent is played instead.
* Release (learned contextual bandit): when our network decides to kick a GK_HOLD (keeper) or a goal kick,
  the kick is aimed at the best of 44 candidates (ground / lofted pass to each teammate) by a learned
  reward model; the kick controls come from the public ball physics.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import IntentAction, intent_availability_hint
from footballworld.contest import contract_sample, expand_team_observation
from footballworld.environment.api import FootballWorld
from footballworld.environment.normalization import normalize_observation
from footballworld.submission import from_numpy, to_numpy
from footballworld.core.constants import RK_GK_HOLD
from keeper_release2 import make_release2  # noqa: E402
from keeper_save import NUM_SAVE, make_keeper_save  # noqa: E402
from shot_aim import CAND_SPECIFIC, make_shot_aim  # noqa: E402

from messi_networks import (  # noqa: E402  (same folder; the evaluator puts it on sys.path)
    actor_hidden,
    dense,
    intent_logits,
    kick_controls,
    kick_hidden,
    load_b50_actor,
    masked_logits,
    route_keeper,
)

TEAM_SIZE = 11
SHOT = 3
RK_GOALKICK = 3
TEAM_IDS = np.asarray([0] * TEAM_SIZE + [1] * TEAM_SIZE, dtype=np.int32)


def canonicalize_player_axis(observations, team_ids=TEAM_IDS):
    """Own-team slots first in every observer's player view (training layout)."""
    n = team_ids.size
    order = np.empty((n, n), dtype=np.int32)
    local_slot = np.empty(n, dtype=np.int32)
    for observer in range(n):
        own = np.flatnonzero(team_ids == team_ids[observer])
        opponent = np.flatnonzero(team_ids != team_ids[observer])
        order[observer] = np.concatenate((own, opponent))
        local_slot[observer] = int(np.flatnonzero(own == observer)[0])
    order_array = jnp.asarray(order)

    def reorder(values):  # leaves are [observer, roster-slot, ...]
        idx = order_array.reshape((n, n) + (1,) * (values.ndim - 2))
        return jnp.take_along_axis(values, jnp.broadcast_to(idx, values.shape), axis=1)

    players = jax.tree_util.tree_map(reorder, observations.players)
    self_state = observations.self_state._replace(
        player_index=jnp.broadcast_to(jnp.asarray(local_slot, jnp.int32), observations.self_state.player_index.shape))
    observer_team = jnp.asarray(team_ids, dtype=jnp.int32)

    def canonical_team_id(value):
        value = jnp.asarray(value, dtype=jnp.int32)
        return jnp.where(value == observer_team, jnp.int32(0),
                         jnp.where(value == (1 - observer_team), jnp.int32(1), value))

    possession = observations.possession._replace(previous_team=canonical_team_id(observations.possession.previous_team))
    restart = observations.restart._replace(team=canonical_team_id(observations.restart.team))
    score_order = jnp.where((jnp.asarray(team_ids, jnp.int32) == 0)[:, None],
                            jnp.asarray([[0, 1]], jnp.int32), jnp.asarray([[1, 0]], jnp.int32))
    score = jnp.take_along_axis(observations.match.score, score_order, axis=-1)
    match = observations.match._replace(
        score=score,
        offside_direct_exempt_team=canonical_team_id(observations.match.offside_direct_exempt_team),
        gk_handling_restricted_team=canonical_team_id(observations.match.gk_handling_restricted_team),
    )
    canonical = observations._replace(self_state=self_state, players=players, possession=possession,
                                      restart=restart, match=match)
    return canonical, local_slot


class Policy:
    def __init__(self, directory: str) -> None:
        path = Path(directory) / "actor.npz"
        self.actor = load_b50_actor(path)
        with np.load(path) as z:
            self.mean = jnp.asarray(z["input_mean"], jnp.float32)
            self.scale = jnp.asarray(z["input_scale"], jnp.float32)
        self.env = FootballWorld()
        self.context = self.env.normalization_context()
        sample = contract_sample()
        self._observation = sample.observations[0]
        self._roster = sample.roster
        self.team = 0
        with np.load(path) as z:
            self.gate = [(jnp.asarray(z[f"gate/w{i}"]), jnp.asarray(z[f"gate/b{i}"]))
                         for i in range(4) if f"gate/w{i}" in z.files]
            self.gate_cw = float(z["gate/concede_weight"]) if "gate/concede_weight" in z.files else 1.0
            self.rel = [(jnp.asarray(z[f"release2/w{i}"]), jnp.asarray(z[f"release2/b{i}"]))
                        for i in range(4) if f"release2/w{i}" in z.files]
            self.rel_mu = jnp.asarray(z["release2/mu"]) if "release2/mu" in z.files else None
            self.rel_sd = jnp.asarray(z["release2/sd"]) if "release2/sd" in z.files else None
            self.aim = [(jnp.asarray(z[f"shotaim/w{i}"]), jnp.asarray(z[f"shotaim/b{i}"]))
                        for i in range(4) if f"shotaim/w{i}" in z.files]
            self.aim_mu = jnp.asarray(z["shotaim/mu"]) if "shotaim/mu" in z.files else None
            self.aim_sd = jnp.asarray(z["shotaim/sd"]) if "shotaim/sd" in z.files else None
            self.aim_margin = float(z["shotaim/margin"]) if "shotaim/margin" in z.files else 0.0
            self.min_shot = float(z["shotaim/min_shot"]) if "shotaim/min_shot" in z.files else -1e9
            self.ka = [(jnp.asarray(z[f"keeperagg/w{i}"]), jnp.asarray(z[f"keeperagg/b{i}"]))
                       for i in range(4) if f"keeperagg/w{i}" in z.files]
            self.ka_mu = jnp.asarray(z["keeperagg/mu"]) if "keeperagg/mu" in z.files else None
            self.ka_sd = jnp.asarray(z["keeperagg/sd"]) if "keeperagg/sd" in z.files else None
            self.ka_margin = float(z["keeperagg/margin"]) if "keeperagg/margin" in z.files else 0.0
        self.gate_margin = float(os.environ.get("GATE_MARGIN", "0.0"))
        self.use_gate = bool(self.gate) and os.environ.get("USE_GATE", "1") == "1"
        self.use_rel = bool(self.rel) and os.environ.get("USE_RELEASE", "1") == "1"
        self.use_aim = bool(self.aim) and os.environ.get("USE_AIM", "1") == "1"
        self.aim_margin = float(os.environ.get("AIM_MARGIN", self.aim_margin))
        self.min_shot = float(os.environ.get("MIN_SHOT", self.min_shot))
        self.use_ka = bool(self.ka) and os.environ.get("USE_KEEPERAGG", "1") == "1"
        self.ka_margin = float(os.environ.get("KEEPERAGG_MARGIN", self.ka_margin))
        self.keeper_save = make_keeper_save(self.env)
        self.release = make_release2(self.env)
        self.shot_aim = make_shot_aim(self.env)
        self._act = jax.jit(self._act_jax)

    def _features(self, observations, roster):
        """Per-player actor features for all 22 observer rows (training layout)."""
        env = self.env
        normalized = normalize_observation(observations, self.context)
        canonical, local_slot = canonicalize_player_axis(normalized)
        flat = jax.vmap(lambda o: env.flatten_observation(o)[0])(canonical)
        integers = flat.int32.astype(jnp.float32)
        roster_features = jnp.stack((
            roster.max_speed.astype(jnp.float32) / 10.0,
            roster.height.astype(jnp.float32) / 2.5,
            roster.reach_height.astype(jnp.float32) / 3.5,
            roster.ball_control.astype(jnp.float32),
            roster.endurance_factor.astype(jnp.float32) / 2.0,
            roster.is_goalkeeper.astype(jnp.float32),
        ), axis=-1)
        features = jnp.concatenate((
            flat.float32.astype(jnp.float32),
            jnp.sign(integers) * jnp.log1p(jnp.abs(integers)) / jnp.log1p(65_536.0),
            flat.boolean.astype(jnp.float32),
            jax.nn.one_hot(jnp.asarray(local_slot), TEAM_SIZE, dtype=jnp.float32),
            roster_features,
        ), axis=-1)
        return (features - self.mean) / self.scale

    @staticmethod
    def _mlp(layers, x):
        for w, b in layers[:-1]:
            x = jax.nn.relu(x @ w + b)
        w, b = layers[-1]
        return x @ w + b

    def _act_jax(self, observation, roster, team):
        env, actor = self.env, self.actor
        full = expand_team_observation(observation)
        rows = lambda x: jax.lax.dynamic_slice_in_dim(x, team * TEAM_SIZE, TEAM_SIZE, 0)
        features = rows(self._features(full, roster))
        available = rows(intent_availability_hint(full, roster, ball=env.ball, stadium=env.stadium,
                                                  reach=env.reach, scale=env.action_scale, body=env.body))
        h = actor_hidden(actor, features)
        logits = masked_logits(intent_logits(actor, features, h, available), available)
        intent = jnp.argmax(logits, -1).astype(jnp.int32)
        if self.use_gate:  # learned shot gate on the actor's hidden vector
            z = self._mlp(self.gate, h).reshape(TEAM_SIZE, 2, 2)
            q = jax.nn.sigmoid(z[..., 0]) - self.gate_cw * jax.nn.sigmoid(z[..., 1])  # [11, (shoot, hold)]
            hold = (intent == SHOT) & (q[:, 1] - q[:, 0] > self.gate_margin)
            alt = jnp.argmax(logits.at[:, SHOT].set(-1e9), -1).astype(jnp.int32)
            intent = jnp.where(hold, alt, intent)
        if self.use_aim:  # learned shot filter: skip shots whose best learned execution value is below min_shot
            mine = jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE == team
            poss = full.players.possessor[team * TEAM_SIZE] & mine
            c0 = jnp.clip(jnp.argmax(poss) - team * TEAM_SIZE, 0, TEAM_SIZE - 1)
            row0 = jax.tree_util.tree_map(lambda x: x[team * TEAM_SIZE + c0], full)
            f0 = self.shot_aim(row0, team, roster.is_goalkeeper)["feats"]
            x0 = jnp.concatenate([f0, jnp.zeros((f0.shape[0], 1), jnp.float32)], -1)
            best0 = jnp.max(self._mlp(self.aim, (x0 - self.aim_mu) / self.aim_sd)[:, 0])
            skip = full.ball.live[0] & jnp.any(poss) & (intent[c0] == SHOT) & (best0 < self.min_shot)
            alt = jnp.argmax(logits[c0].at[SHOT].set(-1e9)).astype(jnp.int32)
            intent = intent.at[c0].set(jnp.where(skip, alt, intent[c0]))
        controls = kick_controls(actor, kick_hidden(actor, features, h), intent, jnp.tanh(dense(actor["controls"], h)))
        is_gk = rows(roster.is_goalkeeper)
        intent, controls = route_keeper(actor, features, available, is_gk, intent, controls)
        if self.use_rel:  # learned release (GK_HOLD keeper / goal-kick taker), only when our net kicks
            kind = full.restart.kind[0]
            ours = full.restart.team[team * TEAM_SIZE] == team
            held = (kind == RK_GK_HOLD) & ours
            gkick = (kind == RK_GOALKICK) & ours
            taker_slot = jnp.argmax(full.players.restart_taker[team * TEAM_SIZE])
            k = jnp.where(held, jnp.argmax(is_gk), jnp.clip(taker_slot - team * TEAM_SIZE, 0, TEAM_SIZE - 1))
            taker_ours = jnp.any(full.players.restart_taker[team * TEAM_SIZE] & (jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE == team))
            event = (held | (gkick & taker_ours)) & jnp.isin(intent[k], jnp.asarray((2, 3, 4)))
            row = jax.tree_util.tree_map(lambda x: x[team * TEAM_SIZE + k], full)
            cand = self.release(row, team, held)
            x = jnp.concatenate([cand["feats"], jnp.full((cand["feats"].shape[0], 1), held, jnp.float32)], -1)
            s = self._mlp(self.rel, (x - self.rel_mu) / self.rel_sd)[:, 0]
            s = jnp.where(cand["valid"], s, -jnp.inf)
            j = jnp.argmax(s)
            do = event & jnp.any(cand["valid"])
            intent = intent.at[k].set(jnp.where(do, 2, intent[k]))
            controls = controls.at[k, 2:4].set(jnp.where(do, cand["force"][j], controls[k, 2:4]))
            controls = controls.at[k, 4].set(jnp.where(do, cand["launch"][j], controls[k, 4]))
        if self.use_aim:  # learned shot execution (aim point), only when our net already chose SHOT
            mine = jnp.arange(2 * TEAM_SIZE) // TEAM_SIZE == team
            poss = full.players.possessor[team * TEAM_SIZE] & mine
            c = jnp.clip(jnp.argmax(poss) - team * TEAM_SIZE, 0, TEAM_SIZE - 1)
            shoot = full.ball.live[0] & jnp.any(poss) & (intent[c] == SHOT)
            row = jax.tree_util.tree_map(lambda x: x[team * TEAM_SIZE + c], full)
            cand = self.shot_aim(row, team, roster.is_goalkeeper)
            f = cand["feats"]
            xc = jnp.concatenate([f, jnp.zeros((f.shape[0], 1), jnp.float32)], -1)
            xo = jnp.concatenate([f[0].at[jnp.asarray(CAND_SPECIFIC)].set(0.0), jnp.ones((1,), jnp.float32)])
            sc = self._mlp(self.aim, (xc - self.aim_mu) / self.aim_sd)[:, 0]
            so = self._mlp(self.aim, (xo[None] - self.aim_mu) / self.aim_sd)[0, 0]
            j = jnp.argmax(sc)
            do = shoot & (sc[j] > so + self.aim_margin)
            controls = controls.at[c, 2:4].set(jnp.where(do, cand["force"][j], controls[c, 2:4]))
            controls = controls.at[c, 4].set(jnp.where(do, cand["launch"][j], controls[c, 4]))
            controls = controls.at[c, 5:7].set(jnp.where(do, 0.0, controls[c, 5:7]))
        if self.use_ka:  # AggreVaTe keeper: move target x catch request (CONTROL) while an opponent shot is on its way
            kg = jnp.argmax(is_gk)
            grow = jax.tree_util.tree_map(lambda x: x[team * TEAM_SIZE + kg], full)
            sv = self.keeper_save(grow, team, full.ball.live[0])
            f = sv["feats"]
            c = jnp.arange(2 * NUM_SAVE)
            xc = jnp.concatenate([f[c % NUM_SAVE], (c // NUM_SAVE)[:, None].astype(jnp.float32),
                                  jnp.zeros((2 * NUM_SAVE, 1), jnp.float32)], -1)
            xo = jnp.concatenate([f[0].at[jnp.asarray((7, 8, 9))].set(0.0), jnp.zeros((1,), jnp.float32),
                                  jnp.ones((1,), jnp.float32)])
            pc = jax.nn.sigmoid(self._mlp(self.ka, (xc - self.ka_mu) / self.ka_sd)[:, 0])  # P(goal against)
            po = jax.nn.sigmoid(self._mlp(self.ka, (xo[None] - self.ka_mu) / self.ka_sd)[0, 0])
            j = jnp.argmin(pc)
            do = sv["shot"] & jnp.any(is_gk) & (pc[j] < po - self.ka_margin)
            controls = controls.at[kg, 0:2].set(jnp.where(do, sv["move"][j % NUM_SAVE], controls[kg, 0:2]))
            intent = intent.at[kg].set(jnp.where(do & (j // NUM_SAVE == 1), 1, intent[kg]))
        return IntentAction.from_array(intent, controls)

    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self.team = int(team)

    def act(self, observation: dict, roster: dict) -> dict:
        obs, ros = from_numpy(self._observation, observation), from_numpy(self._roster, roster)
        action = self._act(obs, ros, jnp.int32(self.team))
        return {k: np.array(v) for k, v in to_numpy(action).items()}
