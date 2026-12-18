"""Turn MESSI observations into fixed-length float vectors for the networks.

Design Ref: docs/02-design/features/mappo-network.design.md §3.2-§3.4

* ``actor_inputs``: every leaf of the normalized player observation, one row
  per observer slot. Integer categories become one-hot vectors, absolute team
  numbers become "mine / opponent / none" relative to the observer, and player
  indices are already per-slot flags in MESSI.
* ``critic_inputs``: every leaf of ``env.global_state_view`` (except the
  arbitrary ``player_id``), rotated into each agent's attacking frame, plus an
  agent-slot one-hot.

``jax.nn.one_hot`` maps out-of-range codes (the ``-1`` sentinels) to an
all-zero vector, so "no team" / "no player" needs no special case.
"""

from functools import partial

import jax
import jax.numpy as jnp

from footballworld.core.constants import RESTART_COUNT, YELLOW_CARD_SEND_OFF_COUNT
from footballworld.core.contact import (
    INTENT_COUNT,
    INTENT_SOURCE_COUNT,
    LAW11_EFFECT_COUNT,
    MECHANISM_COUNT,
    OUTCOME_COUNT,
)
from footballworld.environment.action_availability import intent_availability_hint

PERIOD_COUNT = 2  # first half, second half (clock.py)
YELLOW_LEVELS = YELLOW_CARD_SEND_OFF_COUNT + 1  # 0, 1, 2+


# ----------------------------------------------------------------------------
# Encoding helpers
# ----------------------------------------------------------------------------
def _f(x):
    return jnp.asarray(x, dtype=jnp.float32)


def _scalar(x):
    """A scalar leaf as a length-1 float vector."""
    return jnp.reshape(_f(x), (1,))


def _column(x):
    """A per-slot ``[N]`` leaf as an ``[N, 1]`` float column."""
    return _f(x)[:, None]


def _one_hot(code, size):
    return jax.nn.one_hot(jnp.asarray(code, dtype=jnp.int32), size, dtype=jnp.float32)


def _team_relative(team, my_team):
    """Absolute team code (-1/0/1) -> one-hot [mine, opponent, none]."""
    team = jnp.asarray(team, dtype=jnp.int32)
    mine = team == my_team
    opponent = team == 1 - my_team
    return _f(jnp.stack([mine, opponent, ~(mine | opponent)], axis=-1))


def _yellow(cards):
    return _one_hot(jnp.minimum(jnp.asarray(cards, jnp.int32), YELLOW_LEVELS - 1),
                    YELLOW_LEVELS)


def _mine_first(pair, my_team):
    """A per-team ``[2]`` leaf (score) reordered as [mine, opponent]."""
    pair = _f(pair)
    return jnp.stack([pair[my_team], pair[1 - my_team]])


def _rotate_xyz(vector, direction):
    """Rotate a 3-vector by 180 degrees about z when direction is -1."""
    vector = _f(vector)
    return jnp.concatenate([vector[:2] * direction, vector[2:]])


def _clock_blocks(clock):
    return [
        ("period", _one_hot(clock.period - 1, PERIOD_COUNT)),
        ("period_regulation_progress", _scalar(clock.period_regulation_progress)),
        ("match_regulation_progress", _scalar(clock.match_regulation_progress)),
        ("dead_ball_accrued_fraction", _scalar(clock.dead_ball_accrued_fraction)),
        ("added_time_active", _scalar(clock.added_time_active)),
        ("added_time_elapsed_fraction", _scalar(clock.added_time_elapsed_fraction)),
        ("added_time_remaining_fraction", _scalar(clock.added_time_remaining_fraction)),
        ("period_dead_ball_counter", _scalar(clock.period_dead_ball_counter)),
        ("added_time_elapsed_counter", _scalar(clock.added_time_elapsed_counter)),
        ("added_time_remaining_counter", _scalar(clock.added_time_remaining_counter)),
    ]


def _last_contact_blocks(contact):
    return [
        ("last_contact_mechanism", _one_hot(contact.mechanism, MECHANISM_COUNT)),
        ("last_contact_intent", _one_hot(contact.intent, INTENT_COUNT)),
        ("last_contact_intent_source", _one_hot(contact.intent_source, INTENT_SOURCE_COUNT)),
        ("last_contact_outcome", _one_hot(contact.outcome, OUTCOME_COUNT)),
        ("last_contact_restart_kind", _one_hot(contact.restart_kind, RESTART_COUNT)),
        ("last_contact_law11_effect", _one_hot(contact.law11_effect, LAW11_EFFECT_COUNT)),
        ("last_contact_kick_applied", _scalar(contact.kick_applied)),
    ]


def _concat(blocks, axis=-1):
    return jnp.concatenate([value for _, value in blocks], axis=axis)


def _layout(named_blocks_fn, *args):
    """Name -> slice of the concatenated vector, derived from the same blocks.

    The blocks are only traced (``jax.eval_shape``), so this is cheap.
    """

    names = []

    def values_only(*inner):
        blocks = named_blocks_fn(*inner)
        names[:] = [name for name, _ in blocks]
        return [value for _, value in blocks]

    shapes = jax.eval_shape(values_only, *args)
    layout, start = {}, 0
    for name, shape in zip(names, shapes):
        width = shape.shape[-1]
        layout[name] = slice(start, start + width)
        start += width
    return layout


# ----------------------------------------------------------------------------
# Actor input (Design §3.3): one observer, every observation leaf
# ----------------------------------------------------------------------------
def _actor_slot_blocks(obs, team_id, is_goalkeeper):
    """Per-slot columns, each ``[N, k]``; 26 features per slot."""

    p = obs.players
    my_team = team_id[obs.self_state.player_index]
    return [
        ("relative_position", _f(p.relative_position)),
        ("relative_velocity", _f(p.relative_velocity)),
        ("facing_sin", _column(p.facing_sin)),
        ("facing_cos", _column(p.facing_cos)),
        ("stamina_long", _column(p.stamina_long)),
        ("stamina_short", _column(p.stamina_short)),
        ("challenge_recovery", _column(p.challenge_recovery_substeps)),
        ("contact_lock", _column(p.contact_lock_substeps)),
        ("aerial_recovery", _column(p.aerial_recovery_substeps)),
        ("possession_loss_lock", _column(p.possession_loss_lock_substeps)),
        ("yellow_cards", _yellow(p.yellow_cards)),
        ("on_pitch", _column(p.on_pitch)),
        ("sent_off", _column(p.sent_off)),
        ("offside", _column(p.offside)),
        ("possessor", _column(p.possessor)),
        ("restart_taker", _column(p.restart_taker)),
        ("release_taker", _column(p.release_taker)),
        ("last_actor", _column(p.last_actor)),
        ("contact_may_occur", _column(p.contact_may_occur_this_frame)),
        # Added from roster metadata: MESSI observations carry no team per slot.
        ("is_teammate", _column(team_id == my_team)),
        ("is_opponent", _column(team_id == 1 - my_team)),
        ("is_goalkeeper", _column(is_goalkeeper)),
    ]


def _actor_blocks(obs, team_id, is_goalkeeper, max_team_size):
    me = obs.self_state.player_index
    my_team = team_id[me]
    slots = jnp.arange(team_id.shape[0])
    # Position of the observer among its own team's slots, for weight sharing.
    team_rank = jnp.sum((team_id == my_team) & (slots < me))
    players = _concat(_actor_slot_blocks(obs, team_id, is_goalkeeper), axis=1)
    possession = obs.possession
    restart = obs.restart
    release = obs.restart_release
    match = obs.match
    return [
        ("valid", _scalar(obs.valid)),
        ("self_position", _f(obs.self_state.position)),
        ("self_velocity", _f(obs.self_state.velocity)),
        ("team_rank", _one_hot(team_rank, max_team_size)),
        ("players", jnp.reshape(players, (-1,))),
        ("ball_relative_state", _f(obs.ball.relative_state)),
        ("ball_live", _scalar(obs.ball.live)),
        ("previous_team", _team_relative(possession.previous_team, my_team)),
        ("control_ticks", _scalar(possession.control_ticks)),
        *_last_contact_blocks(possession.last_contact),
        ("restart_kind", _one_hot(restart.kind, RESTART_COUNT)),
        ("restart_team", _team_relative(restart.team, my_team)),
        ("restart_substeps_remaining", _scalar(restart.substeps_remaining)),
        ("restart_indirect", _scalar(restart.indirect)),
        ("release_active", _scalar(release.active)),
        ("release_untouched", _scalar(release.untouched)),
        ("release_kind", _one_hot(release.kind, RESTART_COUNT)),
        ("release_indirect", _scalar(release.indirect)),
        ("release_law11_direct_exempt", _scalar(release.law11_direct_exempt)),
        ("release_mechanism", _one_hot(release.release_mechanism, MECHANISM_COUNT)),
        ("score", _mine_first(match.score, my_team)),
        ("control_tick", _scalar(match.control_tick)),
        ("offside_direct_exempt_team",
         _team_relative(match.offside_direct_exempt_team, my_team)),
        ("gk_handling_restricted_team",
         _team_relative(match.gk_handling_restricted_team, my_team)),
        *_clock_blocks(match.clock),
    ]


def _actor_row(obs, team_id, is_goalkeeper, max_team_size):
    return _concat(_actor_blocks(obs, team_id, is_goalkeeper, max_team_size))


def actor_input_dim(n_players, max_team_size=11):
    """115 + max_team_size + 26 * n_players (698 for 11v11)."""
    return 115 + max_team_size + 26 * n_players


def actor_inputs(obs, roster, max_team_size=11):
    """``env.observe_all`` + ``env.roster_metadata`` -> ``[N, D_actor]`` float32.

    Rows follow MESSI's observer-slot order. For parallel environments wrap
    this in ``jax.vmap``.
    """

    team_id = jnp.asarray(roster.team_id, dtype=jnp.int32)
    is_goalkeeper = jnp.asarray(roster.is_goalkeeper)
    row = partial(_actor_row, team_id=team_id, is_goalkeeper=is_goalkeeper,
                  max_team_size=max_team_size)
    return jax.vmap(row)(obs)


def actor_feature_layout(obs, roster, max_team_size=11):
    """Return (row layout, per-slot layout): name -> slice.

    ``players`` in the row layout is the flattened ``[N, 26]`` per-slot block;
    reshape it to ``[N, 26]`` and index it with the per-slot layout.
    """

    team_id = jnp.asarray(roster.team_id, dtype=jnp.int32)
    is_goalkeeper = jnp.asarray(roster.is_goalkeeper)
    first = jax.tree.map(lambda leaf: leaf[0], obs)
    row = _layout(partial(_actor_blocks, team_id=team_id, is_goalkeeper=is_goalkeeper,
                          max_team_size=max_team_size), first)
    slot = _layout(partial(_actor_slot_blocks, team_id=team_id,
                           is_goalkeeper=is_goalkeeper), first)
    return row, slot


# ----------------------------------------------------------------------------
# Critic input (Design §3.4): global state seen from agent i's team
# ----------------------------------------------------------------------------
def _critic_slot_blocks(agent, state, offside):
    """Per-slot columns, each ``[N, k]``; 30 features per slot."""

    p = state.players
    team_id = jnp.asarray(p.team_id, dtype=jnp.int32)
    my_team = team_id[agent]
    direction = state.attack_direction[my_team]
    slots = jnp.arange(team_id.shape[0])
    return [
        ("position", _f(p.position) * direction),
        ("velocity", _f(p.velocity) * direction),
        ("body_forward", _f(p.body_forward) * direction),
        ("is_teammate", _column(team_id == my_team)),
        ("is_opponent", _column(team_id == 1 - my_team)),
        ("on_pitch", _column(p.on_pitch)),
        ("sent_off", _column(p.sent_off)),
        ("is_goalkeeper", _column(p.is_goalkeeper)),
        ("max_speed", _column(p.max_speed)),
        ("reach_height", _column(p.reach_height)),
        ("height", _column(p.height)),
        ("ball_control", _column(p.ball_control)),
        ("endurance_factor", _column(p.endurance_factor)),
        ("stamina_long", _column(p.stamina_long)),
        ("stamina_short", _column(p.stamina_short)),
        ("challenge_recovery", _column(p.challenge_recovery_substeps)),
        ("contact_lock", _column(p.contact_lock_substeps)),
        ("aerial_recovery", _column(p.aerial_recovery_substeps)),
        ("possession_loss_lock", _column(p.possession_loss_lock_substeps)),
        ("yellow_cards", _yellow(p.yellow_cards)),
        ("is_possessor", _column(slots == state.possession.player)),
        ("is_restart_taker", _column(slots == state.restart.taker)),
        ("is_release_taker", _column(slots == state.restart_release.taker)),
        ("is_last_actor", _column(slots == state.possession.last_contact.actor)),
        ("offside_flagged", _column(offside.flagged)),
    ]


def _critic_blocks(agent, state, offside):
    team_id = jnp.asarray(state.players.team_id, dtype=jnp.int32)
    n_players = team_id.shape[0]
    my_team = team_id[agent]
    direction = state.attack_direction[my_team]
    players = _concat(_critic_slot_blocks(agent, state, offside), axis=1)
    possession = state.possession
    restart = state.restart
    release = state.restart_release
    return [
        ("control_tick", _scalar(state.control_tick)),
        *_clock_blocks(state.clock),
        ("ball_position", _rotate_xyz(state.ball.position, direction)),
        ("ball_velocity", _rotate_xyz(state.ball.velocity, direction)),
        ("ball_spin", _rotate_xyz(state.ball.spin, direction)),
        ("ball_live", _scalar(state.ball.live)),
        ("players", jnp.reshape(players, (-1,))),
        ("attack_direction", _scalar(direction)),
        ("kickoff_team", _team_relative(state.kickoff_team, my_team)),
        ("possession_team", _team_relative(possession.team, my_team)),
        ("previous_team", _team_relative(possession.previous_team, my_team)),
        ("control_ticks", _scalar(possession.control_ticks)),
        *_last_contact_blocks(possession.last_contact),
        ("restart_kind", _one_hot(restart.kind, RESTART_COUNT)),
        ("restart_team", _team_relative(restart.team, my_team)),
        ("restart_substeps_remaining", _scalar(restart.substeps_remaining)),
        ("restart_indirect", _scalar(restart.indirect)),
        ("restart_opened_control_tick", _scalar(restart.opened_control_tick)),
        ("score", _mine_first(state.score, my_team)),
        ("release_active", _scalar(release.active)),
        ("release_untouched", _scalar(release.untouched)),
        ("release_kind", _one_hot(release.kind, RESTART_COUNT)),
        ("release_team", _team_relative(release.team, my_team)),
        ("release_indirect", _scalar(release.indirect)),
        ("release_law11_direct_exempt", _scalar(release.law11_direct_exempt)),
        ("release_mechanism", _one_hot(release.release_mechanism, MECHANISM_COUNT)),
        ("gk_backpass_team", _team_relative(state.gk_backpass_team, my_team)),
        ("dead_ball_control_ticks", _scalar(state.dead_ball_control_ticks)),
        ("first_half_wall_end_tick", _scalar(state.first_half_wall_end_tick)),
        ("first_half_wall_end_known", _scalar(state.first_half_wall_end_known)),
        ("first_half_live_extension_ticks", _scalar(state.first_half_live_extension_ticks)),
        ("penalty_completion_active", _scalar(state.penalty_completion_active)),
        ("penalty_completion_team", _team_relative(state.penalty_completion_team, my_team)),
        ("restart_layout_ready", _scalar(state.restart_layout_ready)),
        ("offside_direct_exempt_team", _team_relative(offside.direct_exempt_team, my_team)),
        ("agent_slot", _one_hot(agent, n_players)),
    ]


def critic_input_dim(n_players):
    """130 + 31 * n_players (812 for 11v11)."""
    return 130 + 31 * n_players


def critic_inputs(global_view):
    """``env.global_state_view`` -> ``[N, D_critic]`` float32, row i = agent i.

    Team membership comes from the global state itself, so no roster is needed.
    """

    state, offside = global_view.state, global_view.offside
    n_players = state.players.team_id.shape[0]
    agents = jnp.arange(n_players, dtype=jnp.int32)
    return jax.vmap(lambda agent: _concat(_critic_blocks(agent, state, offside)))(agents)


def critic_feature_layout(global_view):
    """Return (row layout, per-slot layout) for ``critic_inputs`` rows."""

    state, offside = global_view.state, global_view.offside
    agent = jnp.int32(0)
    row = _layout(lambda a: _critic_blocks(a, state, offside), agent)
    slot = _layout(lambda a: _critic_slot_blocks(a, state, offside), agent)
    return row, slot


# ----------------------------------------------------------------------------
# Intent availability (strict, observation-causal MESSI mask)
# ----------------------------------------------------------------------------
def intent_availability(env, rollout):
    """``[N, 6]`` bool mask of intents MESSI can physically/legally execute.

    Uses the SI observation, so it costs one extra observation per step.
    """

    return intent_availability_hint(
        env.observe_all_si(rollout),
        env.roster_metadata_si(rollout),
        ball=env.ball,
        stadium=env.stadium,
        reach=env.reach,
        scale=env.action_scale,
        body=env.body,
    )
