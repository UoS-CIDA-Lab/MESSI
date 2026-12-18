"""gunebami - MESSI league entry: MAPPO actors chosen by formation role.

Trained in rl/mappo of our course repository. Two families of actors can be
mixed, one per formation role (``weights.npz``, ``role_model``):

* pipeline actors (rule demonstrations -> BC -> DAgger -> self-play MAPPO ->
  FTW-style population): 6 intent logits + 7 control means, inputs scaled by
  the frozen demonstration statistics, played greedily.
* NPC actors (MAPPO with an extra 7th intent "NPC" = hand the player to the
  built-in rule): inputs not scaled; the NPC weight is multiplied by epsilon.
  ``mode`` per model: 0 greedy (argmax of all 7), 1 sampled as in their
  evaluation (intent and controls), 2 sampled only while NPC may be chosen and
  greedy (6 actions, mean controls) while it is closed, 3 NPC drawn with its
  probability, otherwise greedy over the 6 actions. When a player picks NPC the
  built-in rule (``footballworld.submission.RulePolicy``) controls it for 3 s,
  after which NPC is closed for another 3 s. They were
  trained as team 0 only, so for team 1 their per-slot player block is given in
  team-0 order (own team's 11 slots first), the layout they learned.

Roles come from the manager's tactics (``on_tactics``); until the first tactics
arrive they are classified from the kickoff positions.

The network input is rebuilt exactly as in training: the SI observation rows
-> footballworld's ``normalize_observation`` -> ``actor_features.actor_inputs``
(a copy of our training feature code) -> the model's input scaling. The intent
mask is footballworld's ``intent_availability_hint`` (MOVE always allowed).
"""

import json
from functools import partial
from pathlib import Path

import jax

jax.config.update("jax_threefry_partitionable", False)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from actor_features import actor_feature_layout, actor_inputs  # noqa: E402  (same folder)
from footballworld.contest import TEAM_SIZE, contract_sample  # noqa: E402
from footballworld.environment.action_availability import intent_availability_hint  # noqa: E402
from footballworld.environment.api import FootballWorld  # noqa: E402
from footballworld.environment.normalization import normalize_observation  # noqa: E402
from footballworld.environment.tactics import ROLE_COUNT, classify_formation_roles  # noqa: E402
from footballworld.submission import from_numpy  # noqa: E402

MASKED_LOGIT = -1.0e9
MOVE_INTENT = 0
NPC_INTENT = 6
ROLE_CENTRE_MIDFIELDER = 3


def _forward(params, x):
    """Actor trunk (tanh) -> 7 intent logits and tanh-squashed control means."""

    hidden = x
    for layer in params["trunk"]:
        hidden = jnp.tanh(hidden @ layer["w"] + layer["b"])
    logits = hidden @ params["intent"]["w"] + params["intent"]["b"]
    mean = jnp.tanh(hidden @ params["mean"]["w"] + params["mean"]["b"])
    return logits, mean


def load_weights(path):
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        models = []
        for m in range(meta["models"]):
            p = f"m{m}/"
            w, b = data[f"{p}intent/w"], data[f"{p}intent/b"]
            if w.shape[1] == NPC_INTENT:          # 6-intent actor: add a closed NPC column
                w = np.concatenate([w, np.zeros((w.shape[0], 1), w.dtype)], axis=1)
                b = np.concatenate([b, np.zeros((1,), b.dtype)])
            models.append({
                "trunk": [{"w": data[f"{p}trunk{i}/w"], "b": data[f"{p}trunk{i}/b"]}
                          for i in range(meta["layers"])],
                "intent": {"w": w, "b": b},
                "mean": {"w": data[f"{p}mean/w"], "b": data[f"{p}mean/b"]},
                "log_std": data[f"{p}log_std"],
                "scale": {"mean": data[f"{p}scale/mean"], "std": data[f"{p}scale/std"],
                          "clip": data[f"{p}scale/clip"]},
                "npc": np.asarray(data[f"{p}npc"], np.bool_),
                "mode": np.asarray(data[f"{p}mode"], np.int32) if f"{p}mode" in data.files
                else np.asarray(1 if bool(data[f"{p}sample"]) else 0, np.int32),
                "epsilon": np.asarray(data[f"{p}epsilon"], np.float32),
                "team0_only": np.asarray(data[f"{p}team0_only"], np.bool_)
                if f"{p}team0_only" in data.files else np.asarray(False),
            })
        role_model = np.asarray(data["role_model"], np.int32)
    stacked = jax.tree.map(lambda *leaves: jnp.asarray(np.stack(leaves)), *models)
    return stacked, role_model, meta


class Policy:
    def __init__(self, directory: str) -> None:
        env = FootballWorld()
        sample = contract_sample()
        self._observation = sample.observations[0]
        self._roster = sample.roster
        self.models, self.role_model, self.meta = load_weights(Path(directory) / "weights.npz")
        self.model_npc = np.asarray(self.models["npc"], np.bool_)
        context = env.normalization_context()
        hint = partial(intent_availability_hint, ball=env.ball, stadium=env.stadium,
                       reach=env.reach, scale=env.action_scale, body=env.body)
        fps = float(env.timebase.control_fps)
        self.duration = max(1, int(round(3.0 * fps)))   # NPC option length (training: 3 s)
        self.cooldown = max(0, int(round(3.0 * fps)))   # then NPC closed for 3 s

        layout, _ = actor_feature_layout(normalize_observation(self._observation, context),
                                         self._roster, TEAM_SIZE)
        block = layout["players"]
        n_slots = 2 * TEAM_SIZE

        def forward_rows(models, observation, roster, which, team):
            """Logits and control means of every player's own model."""

            x = actor_inputs(normalize_observation(observation, context), roster, TEAM_SIZE)
            players = x[:, block].reshape(TEAM_SIZE, n_slots, -1)
            team0_order = jnp.concatenate([players[:, TEAM_SIZE:], players[:, :TEAM_SIZE]], axis=1)
            x_swapped = x.at[:, block].set(team0_order.reshape(TEAM_SIZE, -1))

            def one(params):
                s = params["scale"]
                xin = jnp.where(params["team0_only"] & (team == 1), x_swapped, x)
                return _forward(params, jnp.clip((xin - s["mean"]) / s["std"], -s["clip"], s["clip"]))

            logits, means = jax.vmap(one)(models)                        # [M, 11, .]
            rows = jnp.arange(TEAM_SIZE)
            return logits[which, rows], means[which, rows]

        def decide(models, observation, roster, which, team, gate, key):
            logits, means = forward_rows(models, observation, roster, which, team)
            available = hint(observation, roster).at[:, MOVE_INTENT].set(True)
            mask = jnp.concatenate([available, (gate & models["npc"][which])[:, None]], axis=1)
            epsilon = models["epsilon"][which]
            logits = logits.at[:, NPC_INTENT].add(jnp.log(jnp.maximum(epsilon, 1e-12)))
            logits = jnp.where(mask, logits, MASKED_LOGIT)
            key, k_intent, k_control, k_coin = jax.random.split(key, 4)
            sampled = jax.random.categorical(k_intent, logits, axis=-1)
            greedy7 = jnp.argmax(logits, axis=-1)
            greedy6 = jnp.argmax(logits[:, :NPC_INTENT], axis=-1)
            npc_open = mask[:, NPC_INTENT]
            p_npc = jax.nn.softmax(logits, axis=-1)[:, NPC_INTENT]
            coin = npc_open & (jax.random.uniform(k_coin, p_npc.shape) < p_npc)
            mode = models["mode"][which]
            intent = jnp.select(
                [mode == 1, mode == 2, mode == 3],
                [sampled, jnp.where(npc_open, sampled, greedy6),
                 jnp.where(coin, NPC_INTENT, greedy6)], greedy7)
            noise = jax.random.normal(k_control, means.shape) * jnp.exp(models["log_std"][which])
            controls = jnp.where((mode == 1)[:, None], means + noise, means)
            return intent.astype(jnp.int32), jnp.clip(controls, -1.0, 1.0), key

        self._forward_rows = jax.jit(forward_rows)
        self._decide = jax.jit(decide)
        self.rule = None
        if self.model_npc.any():
            from footballworld.submission import RulePolicy
            self.rule = RulePolicy()
        self.team = 0
        self.roles = np.full(TEAM_SIZE, ROLE_CENTRE_MIDFIELDER, np.int32)
        self._reset_options()
        self.key = jax.random.key(0)

    # -- roles and NPC options ------------------------------------------------------------
    def _slots(self):
        return slice(self.team * TEAM_SIZE, (self.team + 1) * TEAM_SIZE)

    def _roles_from_positions(self, observation, roster):
        anchors = np.zeros((2 * TEAM_SIZE, 2), np.float32)
        anchors[self._slots()] = np.asarray(observation["self_state"]["position"], np.float32)
        roles = classify_formation_roles(jnp.asarray(anchors), jnp.asarray(roster["team_id"]),
                                         jnp.asarray(roster["is_goalkeeper"]))
        return np.asarray(roles)[self._slots()]

    def _set_roles(self, roles):
        roles = np.asarray(roles, np.int32)
        self.roles = np.where((roles >= 0) & (roles < ROLE_COUNT), roles,
                              ROLE_CENTRE_MIDFIELDER).astype(np.int32)

    def _reset_options(self):
        self.option_left = np.zeros(TEAM_SIZE, np.int32)
        self.cooldown_left = np.zeros(TEAM_SIZE, np.int32)

    # -- league interface ----------------------------------------------------------------
    def reset(self, team: int, observation: dict, roster: dict) -> None:
        self.team = int(team)
        self._reset_options()
        self.key = jax.random.key(int(np.random.SeedSequence().generate_state(1)[0]))
        try:
            self._set_roles(self._roles_from_positions(observation, roster))
        except Exception:            # roles are only a model choice; never fail on them
            self._set_roles(np.full(TEAM_SIZE, ROLE_CENTRE_MIDFIELDER))
        if self.rule is not None:
            self.rule.reset(team, observation, roster)

    def on_tactics(self, tactics: dict, roster: dict) -> None:
        if bool(np.asarray(tactics["valid"])):
            self._set_roles(np.asarray(tactics["formation_role"])[self._slots()])
        if self.rule is not None:
            self.rule.on_tactics(tactics, roster)

    def on_roster_change(self, observation: dict, previous_roster: dict, roster: dict) -> None:
        if self.rule is not None:
            self.rule.on_roster_change(observation, previous_roster, roster)

    def act(self, observation: dict, roster: dict) -> dict:
        which = self.role_model[self.roles]
        decision = self.option_left == 0
        gate = decision & (self.cooldown_left == 0)
        intent, controls, self.key = self._decide(
            self.models, from_numpy(self._observation, observation),
            from_numpy(self._roster, roster), jnp.asarray(which), jnp.int32(self.team),
            jnp.asarray(gate), self.key)
        intent = np.asarray(intent, np.int32).copy()
        controls = np.asarray(controls, np.float32).copy()
        if self.rule is not None:
            rule = self.rule.act(observation, roster)      # every step: keeps its state current
            npc_start = decision & (intent == NPC_INTENT)
            follow = ((~decision) | npc_start) & self.model_npc[which]
            rule_controls = np.concatenate(
                [np.asarray(rule["move"]), np.asarray(rule["force_to_ball"]),
                 np.asarray(rule["launch"])[:, None], np.asarray(rule["spin"])], axis=1)
            intent = np.where(follow, np.asarray(rule["intent"], np.int32), intent)
            controls = np.where(follow[:, None], rule_controls, controls).astype(np.float32)
            in_option = self.option_left > 0
            ending = (in_option & (self.option_left == 1)) | (npc_start & (self.duration == 1))
            self.option_left = np.where(npc_start, self.duration - 1,
                                        np.where(in_option, self.option_left - 1, 0))
            self.cooldown_left = np.where(ending, self.cooldown,
                                          np.maximum(self.cooldown_left - 1, 0))
            self.option_left = self.option_left.astype(np.int32)
            self.cooldown_left = self.cooldown_left.astype(np.int32)
        intent = np.where(intent == NPC_INTENT, MOVE_INTENT, intent).astype(np.int32)
        return {"intent": intent, "move": controls[:, 0:2],
                "force_to_ball": controls[:, 2:4], "launch": controls[:, 4],
                "spin": controls[:, 5:7]}
