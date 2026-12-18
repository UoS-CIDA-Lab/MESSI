"""Position policy adapter: only public team observations and roster enter inference."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from footballworld import FootballWorld
from footballworld.contest import contract_sample
from footballworld.environment.normalization import normalize_observation, normalize_roster_metadata
from footballworld.environment.action_availability import intent_availability_hint
from footballworld.core.action import IntentAction
from footballworld.submission import RulePolicy, from_numpy, to_numpy
from obs_encoder import encode_mlp_observation
from mlp_actor import MLPActorBackbone
from action_head import HybridActionHead
from action_sampling import sample_action
from intent_guard import apply_retouch_guard
import field_movement
from gk_movement import limit_gk_move

# Explicitly reproduce the formation-control training transform, not inherited environment vars.
field_movement.MODE = 'formation'
field_movement.CONTACT_MODE = 'settle'


class Policy:
    def __init__(self, directory):
        root = Path(directory)
        receipt = json.loads((root/'provenance.json').read_text())
        self.params = {}
        for role in ('gk','def','mid','fwd'):
            data = (root/(role+'.pkl')).read_bytes()
            if hashlib.sha256(data).hexdigest() != receipt['weights'][role+'.pkl']:
                raise ValueError('weight hash mismatch: '+role)
            self.params[role] = jax.device_put(pickle.loads(data))
        self.env = FootballWorld()
        self.context = self.env.normalization_context()
        sample = contract_sample()
        self.obs_template, self.roster_template = sample.observations[0], sample.roster
        self.backbone = MLPActorBackbone(1024,512)
        self.head = HybridActionHead()
        self.rule = RulePolicy()
        self._predict = jax.jit(self.predict)
        self.team = None

    def reset(self, team, observation, roster):
        if team not in (0,1):
            raise ValueError('invalid team')
        self.team = team
        self.slots = np.arange(11*team,11*(team+1))
        self.roles = np.array([0,1,1,1,1,2,2,2,2,3,3], np.int32)
        self._set_keeper(roster)
        self.tick = 0
        self._predict = jax.jit(self.predict)
        self.rule.reset(team, observation, roster)

    def _set_keeper(self, roster):
        keepers = np.asarray(roster['is_goalkeeper'])[self.slots]
        if keepers.sum() != 1:
            raise ValueError('expected one GK')
        self.roles[keepers] = 0
        self.roles[(~keepers) & (self.roles==0)] = 1
        self.field_indices = np.flatnonzero(~keepers)
        self.gk_indices = np.flatnonzero(keepers)

    def encode(self, obs, roster, roles):
        encoded = encode_mlp_observation(normalize_observation(obs,self.context),
                                          normalize_roster_metadata(roster,self.context))
        if self.team == 1:
            players = encoded[:,:660].reshape(11,22,30)
            players = jnp.concatenate((players[:,11:],players[:,:11]),axis=1)
            encoded = jnp.concatenate((players.reshape(11,660),encoded[:,660:]),axis=-1)
        hints = intent_availability_hint(obs,roster,ball=self.env.ball,stadium=self.env.stadium,
                                         reach=self.env.reach,scale=self.env.action_scale,body=self.env.body)
        return jnp.concatenate((encoded,jax.nn.one_hot(roles,4),hints.astype(jnp.float32)),axis=-1)

    def predict(self, obs, roster, roles, field_indices, gk_indices, reference, key):
        encoded = self.encode(obs,roster,roles)
        distributions=[]
        for name in ('gk','def','mid','fwd'):
            p=self.params[name]
            latent=self.backbone.apply({'params':p['backbone']},encoded)
            distributions.append(self.head.apply({'params':p['head']},latent))
        dist=jax.tree.map(lambda *xs:jnp.stack(xs)[roles,jnp.arange(11)],*distributions)
        dist=apply_retouch_guard(dist,encoded)
        action=reference
        for i,indices in enumerate((field_indices,gk_indices)):
            sample=sample_action(jax.tree.map(lambda x:x[indices],dist),jax.random.fold_in(key,i))
            action=jax.tree.map(lambda x,y:x.at[indices].set(y),action,sample.action)
        anchor=jax.tree.map(lambda x:x[0],obs)
        slots=jnp.asarray(self.slots)
        virtual=NS(players=NS(team_id=jnp.zeros(11,jnp.int32),
                    is_goalkeeper=roster.is_goalkeeper[slots],
                    active=anchor.players.on_pitch[slots]&~anchor.players.sent_off[slots],
                    position=anchor.players.relative_position[slots]+anchor.self_state.position,
                    velocity=anchor.players.relative_velocity[slots]+anchor.self_state.velocity,
                    max_speed=roster.max_speed[slots]),
                   attack_direction=jnp.array([1,-1]),ball=NS(live=anchor.ball.live),
                   restart=NS(kind=anchor.restart.kind,taker=jnp.where(jnp.any(anchor.players.restart_taker[slots]),
                                jnp.argmax(anchor.players.restart_taker[slots]),-1)))
        action=field_movement.field_movement(virtual,action,reference)
        return limit_gk_move(self.env,virtual,action)[0]

    def act(self, observation, roster):
        if self.team is None:
            raise RuntimeError('reset must precede act')
        rule=self.rule.act(observation,roster)
        obs=from_numpy(self.obs_template,observation)
        ros=from_numpy(self.roster_template,roster)
        # A local reproducible RNG; the contract does not expose the match PRNG.
        key=jax.random.fold_in(jax.random.key(10),self.tick)
        action=self._predict(obs,ros,jnp.asarray(self.roles),jnp.asarray(self.field_indices),
                             jnp.asarray(self.gk_indices),IntentAction(**{k:jnp.asarray(v) for k,v in rule.items()}),key)
        self.tick+=1
        return to_numpy(action)

    def on_roster_change(self, observation, previous_roster, roster):
        self._set_keeper(roster)
        self.rule.on_roster_change(observation,previous_roster,roster)

    def on_tactics(self,tactics,roster):
        # Official roles: GK, CB, FB, CM, WM, CF, WF -> trained GK/DEF/MID/FWD.
        detailed=np.asarray(tactics['formation_role'])[self.slots]
        if np.any((detailed<0)|(detailed>6)):
            raise ValueError('unsupported formation role')
        self.roles=np.array([0,1,1,2,2,3,3],np.int32)[detailed]
        self._set_keeper(roster)
        self.rule.on_tactics(tactics,roster)
