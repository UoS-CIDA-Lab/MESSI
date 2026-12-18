"""Pre-action masks and complete, verified open-play rule branches."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.contest import expand_team_observation
from footballworld.core.action import IntentAction
from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_CLEAR, INTENT_CONTROL, INTENT_PASS, INTENT_SHOT

from .features import TEAM_SIZE, identity
from .rule_policy import MacroDecision, MacroStep


INTENT_COUNT = 6
MACRO_INTENTS = jnp.array((INTENT_SHOT, INTENT_PASS, INTENT_CONTROL, INTENT_CLEAR))


class OpenPlayChoices(NamedTuple):
    steps: MacroStep
    mask: jax.Array
    carrier: jax.Array
    opportunity: jax.Array


def has_open_decision(observation, roster, cadence: int):
    row = jnp.arange(TEAM_SIZE)
    slot = observation.self_state.player_index
    tenure = observation.possession.control_ticks
    return jnp.any(
        identity(observation, roster).active
        & observation.players.possessor[row, slot]
        & observation.players.contact_may_occur_this_frame[row, slot]
        & (~roster.is_goalkeeper[slot])
        & (observation.restart.kind == RK_NONE)
        & observation.ball.live
        & (tenure > 0)
        & (tenure % cadence == 0)
    )


def open_play_choices(rule, observation, roster, state, key, cadence, enabled=True) -> OpenPlayChoices:
    """Check the native branches before sampling, including lower-level overrides."""
    expanded = expand_team_observation(observation)
    may_decide = enabled & has_open_decision(observation, roster, cadence)
    planar = jnp.zeros((2 * TEAM_SIZE, 2), dtype=jnp.float32)
    empty = MacroStep(
        IntentAction(jnp.zeros(2 * TEAM_SIZE, dtype=jnp.int32), planar, planar,
                     -jnp.ones(2 * TEAM_SIZE, dtype=jnp.float32), planar),
        state,
        MacroDecision(jnp.int32(0), jnp.int32(0), jnp.bool_(False)),
    )

    def decide(macro):
        return jax.lax.cond(
            (macro == -1) | may_decide,
            lambda value: rule.macro_step(expanded, roster, state, key, value),
            lambda _: empty,
            macro,
        )

    steps = jax.lax.map(decide, jnp.arange(-1, len(MACRO_INTENTS), dtype=jnp.int32))
    carrier = steps.choice.carrier_slot[0] % TEAM_SIZE
    eligible = steps.choice.executed[1:]
    
    eligible &= jnp.count_nonzero(eligible) > 1
    mask = jnp.zeros((TEAM_SIZE, INTENT_COUNT), dtype=jnp.bool_).at[carrier, MACRO_INTENTS].set(eligible)
    return OpenPlayChoices(steps, mask, carrier, may_decide)


def resolve_open_play(options, intents, team):
    """Use the previously validated branch, or the original rule step."""
    intent = intents[options.carrier]
    matches = (MACRO_INTENTS == intent) & options.mask[options.carrier, MACRO_INTENTS]
    index = jnp.where(jnp.any(matches), jnp.argmax(matches) + 1, 0)
    result = jax.tree.map(lambda leaf: leaf[index], options.steps)
    action = jax.tree.map(
        lambda leaf: jax.lax.dynamic_slice_in_dim(leaf, team * TEAM_SIZE, TEAM_SIZE),
        result.action,
    )
    return action, result.state
