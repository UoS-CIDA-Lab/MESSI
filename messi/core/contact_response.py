"""Turn the selected contest result into a deterministic ball and possession response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from messi.core import vec
from messi.core.indexed import add_at, set_at
from messi.core.action import INTENT_CHALLENGE, INTENT_CONTROL, INTENT_MOVE
from messi.core.ball import BallPhysics
from messi.core.boundary import GoalGeometry
from messi.core.constants import (
    DISCIPLINE_RED,
    DISCIPLINE_YELLOW,
    NO_PLAYER,
    NO_TEAM,
    RK_GK_HOLD,
    RK_NONE,
    RK_THROWIN,
)
from messi.core.contact import (
    INTENT_SOURCE_NONE,
    INTENT_SOURCE_POLICY,
    LAW11_DEFLECTION_NO_RESET,
    LAW11_DELIBERATE_PLAY_RESET,
    LAW11_DELIBERATE_SAVE_NO_RESET,
    LAW11_NONE,
    MECHANISM_CHEST,
    MECHANISM_FOOT,
    MECHANISM_GOALKEEPER_HAND,
    MECHANISM_HEAD,
    MECHANISM_NONE,
    OUTCOME_CATCH,
    OUTCOME_DEFLECTION,
    OUTCOME_INTERCEPTION,
    OUTCOME_MISCONTROL,
    OUTCOME_NONE,
    OUTCOME_PARRY,
    OUTCOME_RELEASE,
    OUTCOME_TACKLE_WON,
    OUTCOME_TRAP,
    ContactGeometry,
    ContactPhysics,
    ContactResult,
    PhysicsAction,
    apply_foot_actuation,
    foot_strike_aim,
)
from messi.core.contest import ContestResult
from messi.core.geometry import BallGeometry
from messi.core.goal_frame import GoalFramePhysics
from messi.core.goal_threat import is_goal_threat
from messi.core.movement import PlayerPhysics
from messi.core.impact import (
    SEGMENT_FOOT,
    SEGMENT_HAND,
    SEGMENT_HEAD,
    SEGMENT_TORSO,
    cushion,
    segment_coefficients,
    strike,
)
from messi.core.numeric import require_float32_representable
from messi.core.timebase import MAX_INT32_TICKS, duration_to_ticks

_DIV_EPS = 1.0e-9
_MAX_DYNAMIC_COUNTER_TICKS = MAX_INT32_TICKS - 127


class ContactResolution(NamedTuple):
    state: object
    contact: ContactResult
    contest: ContestResult


@dataclass(frozen=True, slots=True)
class ContactResponsePhysics:
    """Repeated-contact locks and recovery. Except for getting up after a dive, these are
    all times during which a player cannot touch the ball again; movement is not blocked.

    See README "Contact recovery":
    - goalkeeper_dive_recovery_s: time to get up after a full dive (consistent with
      tracking data and Abe et al. 2022).
    - aerial_attempt_recovery_s: apex-to-landing time of a jump (Cerrah et al. 2014) plus
      landing absorption.
    - challenge_recovery_s + lunge: consistent with the shortest intervals between
      consecutive ground duels of the same player in tracking data; not a direct
      measurement.
    - goalkeeper_dive_ground_s: how long a speed cap remains after a full dive. The cap's
      shape is set by ``PlayerPhysics.dive_floor_speed_mps`` and ``getup_speed_gain_mps2``.
      A diving keeper ends on the ground while a jumping catch lands on the feet, so only
      the horizontal effort is used.
    - The rest (active_contact_interval_s, deliberate_kick_contact_lock_s,
      possession_loss_lock_s) prevent the same ball being exchanged repeatedly;
      possession_loss_lock_s is fitted to real-match evidence (see the comment below).

    The ball velocity response comes from the collision law of ``ContactPhysics.impact``.
    """

    active_contact_interval_s: float = 1.0 / 15.0
    deliberate_kick_contact_lock_s: float = 0.21
    challenge_recovery_s: float = 0.08
    max_lunge_extra_recovery_s: float = 0.42
    aerial_attempt_recovery_s: float = 0.5
    goalkeeper_dive_recovery_s: float = 1.3
    goalkeeper_dive_ground_s: float = 3.0
    # Reaction and balance-recovery time before a player who lost the ball to an opponent's
    # contact can touch it again. Chosen from staged duel scenes so the early retake rate of
    # a loser who stays near the ball matches real-match tracking data.
    possession_loss_lock_s: float = 0.5
    # After the lock the dispossessed player is still off balance: for this long each control
    # frame his contact attempt (CONTROL, PASS, SHOOT, CHALLENGE) goes through only with a
    # probability that rises linearly from possession_loss_recovery_floor to 1. A failed draw
    # is an attempt that does not happen (no touch, no foul). 0 = off (lock only).
    # Fitted on staged duel scenes taken from real-match tracking geometries.
    possession_loss_recovery_s: float = 2.0
    possession_loss_recovery_floor: float = 0.0
    # Whether a passive body contact (the ball merely hitting an opponent who did not play it) also gives
    # the old owner the loss lock and recovery above. It is a deflection, not a lost duel: the carrier
    # keeps his balance and may contest the loose ball at once. It stays on because the real-match
    # loser retake curve also counts losses by body deflection.
    passive_contact_loss_lock: bool = True

    def __post_init__(self) -> None:
        for name in (
            "active_contact_interval_s",
            "deliberate_kick_contact_lock_s",
            "challenge_recovery_s",
            "max_lunge_extra_recovery_s",
            "aerial_attempt_recovery_s",
            "goalkeeper_dive_recovery_s",
            "possession_loss_lock_s",
            "possession_loss_recovery_s",
        ):
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 <= value <= 2.0:
                raise ValueError(f"{name} must be in [0, 2]")
        if not isinstance(self.passive_contact_loss_lock, bool):
            raise TypeError("passive_contact_loss_lock must be a bool")
        floor = require_float32_representable(
            "possession_loss_recovery_floor", self.possession_loss_recovery_floor
        )
        if not 0.0 <= floor <= 1.0:
            raise ValueError("possession_loss_recovery_floor must be in [0, 1]")
        ground = require_float32_representable(
            "goalkeeper_dive_ground_s", self.goalkeeper_dive_ground_s
        )
        if not 0.0 <= ground <= 10.0:
            raise ValueError("goalkeeper_dive_ground_s must be in [0, 10]")
        if self.active_contact_interval_s < 0.001:
            raise ValueError("active_contact_interval_s must be at least 0.001")
        if self.deliberate_kick_contact_lock_s < self.active_contact_interval_s:
            raise ValueError(
                "deliberate_kick_contact_lock_s must be at least active_contact_interval_s"
            )


_DEFAULT_CONTACT_PHYSICS = ContactPhysics()
_DEFAULT_RESPONSE_PHYSICS = ContactResponsePhysics()


def _validate_counter_tick_capacity(
    dt: float, response: ContactResponsePhysics
) -> None:
    """Check that float durations fit safely into the dynamic int32 recovery counters."""

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        durations = (
            ("active_contact_interval_s", np.float32(response.active_contact_interval_s)),
            (
                "deliberate_kick_contact_lock_s",
                np.float32(response.deliberate_kick_contact_lock_s),
            ),
            (
                "maximum challenge recovery",
                np.float32(response.challenge_recovery_s)
                + np.float32(response.max_lunge_extra_recovery_s),
            ),
            (
                "maximum aerial recovery",
                np.maximum(
                    np.float32(response.aerial_attempt_recovery_s),
                    np.float32(response.goalkeeper_dive_recovery_s),
                ),
            ),
            ("possession_loss_lock_s", np.float32(response.possession_loss_lock_s)),
            ("possession_loss_recovery_s", np.float32(response.possession_loss_recovery_s)),
            ("goalkeeper_dive_ground_s", np.float32(response.goalkeeper_dive_ground_s)),
        )
        represented_dt = np.float32(dt)
    for name, seconds in durations:
        if seconds <= 0.0:
            continue
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            represented_ticks = seconds / represented_dt
        if (
            not np.isfinite(represented_ticks)
            or represented_ticks > np.float32(_MAX_DYNAMIC_COUNTER_TICKS)
        ):
            raise ValueError(
                f"{name} physics tick count must fit the int32 state counter range"
            )
        try:
            duration_to_ticks(
                seconds,
                dt,
                rounding="ceil",
                minimum=1,
                maximum=_MAX_DYNAMIC_COUNTER_TICKS,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} physics tick count must fit the int32 state counter range"
            ) from error


def resolve_contact_response(
    state,
    roster,
    action: PhysicsAction,
    geometry: ContactGeometry,
    contest: ContestResult,
    *,
    dt: float,
    contact: ContactPhysics = _DEFAULT_CONTACT_PHYSICS,
    response: ContactResponsePhysics = _DEFAULT_RESPONSE_PHYSICS,
    field_half_extent: jax.Array = (52.5, 34.0),
    ball_geometry: BallGeometry = BallGeometry(),
    ball_physics: BallPhysics = BallPhysics(),
    goal_geometry: GoalGeometry = GoalGeometry(),
    goal_frame_physics: GoalFramePhysics = GoalFramePhysics(),
    player_physics: PlayerPhysics = PlayerPhysics(),
) -> ContactResolution:
    """Update the physical response and the minimal causal state of one contest."""

    _validate_counter_tick_capacity(dt, response)
    player_count = state.players.position.shape[0]
    safe_actor = jnp.clip(contest.actor, 0, player_count - 1)
    selected = contest.selected
    mechanism = geometry.mechanism[safe_actor]
    intent = geometry.requested_intent[safe_actor]
    raw_outcome = contest.outcome
    raw_contact = selected & (
        (raw_outcome == OUTCOME_RELEASE)
        | (raw_outcome == OUTCOME_INTERCEPTION)
        | (raw_outcome == OUTCOME_TACKLE_WON)
        | (raw_outcome == OUTCOME_DEFLECTION)
        | (raw_outcome == OUTCOME_CATCH)
        | (raw_outcome == OUTCOME_PARRY)
    )
    foot = mechanism == MECHANISM_FOOT
    chest = mechanism == MECHANISM_CHEST
    head = mechanism == MECHANISM_HEAD
    goalkeeper = mechanism == MECHANISM_GOALKEEPER_HAND
    challenge = geometry.challenge_context[safe_actor]
    caught = raw_contact & goalkeeper & (raw_outcome == OUTCOME_CATCH)
    parried = raw_contact & goalkeeper & (raw_outcome == OUTCOME_PARRY)

    _, _, _, impulse_direction = foot_strike_aim(
        state.ball,
        state.players,
        action,
        safe_actor,
        ball_geometry=ball_geometry,
        config=contact,
    )
    impulse_direction = impulse_direction.astype(state.ball.velocity.dtype)
    player_velocity = jnp.asarray(
        (
            state.players.velocity[safe_actor, 0],
            state.players.velocity[safe_actor, 1],
            0.0,
        ),
        dtype=state.ball.velocity.dtype,
    )
    # Every touch below uses the single collision law of ``impact.py``; only the
    # segment coefficients differ (foot, torso, head, goalkeeper hand).
    impact = contact.impact
    ball_mass_kg = ball_physics.mass_kg
    segment = jnp.where(
        goalkeeper,
        SEGMENT_HAND,
        jnp.where(head, SEGMENT_HEAD, jnp.where(chest, SEGMENT_TORSO, SEGMENT_FOOT)),
    )
    transfer, mass_ratio, segment_speed_max = segment_coefficients(
        impact,
        segment,
        ball_mass_kg,
        foot_speed_max_mps=contact.kick_speed_max_mps,
    )
    cushion_transfer, _, _ = segment_coefficients(
        impact,
        segment,
        ball_mass_kg,
        foot_speed_max_mps=contact.kick_speed_max_mps,
        cushion=True,
    )
    power = action.force_power[safe_actor]
    control_request = (intent == INTENT_CONTROL) | (intent == INTENT_CHALLENGE)
    control_target = (
        player_velocity
        + power * contact.control_request_speed_max_mps * impulse_direction
    )
    cushioned, cushion_feasible = cushion(
        state.ball.velocity,
        player_velocity,
        control_target,
        transfer=cushion_transfer,
        segment_speed_max=segment_speed_max,
    )
    # Deterministic: the touch succeeds when the segment can produce the
    # requested exit velocity within its speed limit.
    control_ok = cushion_feasible
    touched_velocity = cushioned.astype(state.ball.velocity.dtype)
    control_eligible = (
        raw_contact
        & control_request
        & (~head)
        & (~goalkeeper)
        & (
            (raw_outcome == OUTCOME_RELEASE)
            | (raw_outcome == OUTCOME_INTERCEPTION)
            | (raw_outcome == OUTCOME_TACKLE_WON)
        )
    )
    control_success = control_eligible & control_ok
    control_failure = control_eligible & (~control_ok)

    # Strikes: headers, chest and challenge redirects, goalkeeper parries. A
    # parry without force power is a passive hand block facing body_forward.
    gated_parry = power > 0.0
    body_forward = jnp.asarray(
        (
            state.players.body_forward[safe_actor, 0],
            state.players.body_forward[safe_actor, 1],
            0.0,
        ),
        dtype=state.ball.velocity.dtype,
    )
    strike_direction = jnp.where(
        goalkeeper & (~gated_parry), body_forward, impulse_direction
    )
    struck = strike(
        state.ball.velocity,
        player_velocity,
        strike_direction,
        power,
        transfer=transfer,
        mass_ratio=mass_ratio,
        segment_speed_max=segment_speed_max,
        friction_coefficient=impact.friction_coefficient,
    ).astype(state.ball.velocity.dtype)
    incoming_speed = vec.norm(state.ball.velocity)
    foot_envelope = jnp.maximum(
        incoming_speed, jnp.asarray(contact.kick_speed_max_mps, struck.dtype)
    )
    struck_speed = vec.norm(struck)
    struck = jnp.where(
        foot,
        struck * jnp.minimum(1.0, foot_envelope / (struck_speed + _DIV_EPS)),
        struck,
    )
    redirected = struck
    parried_velocity = struck
    # A deliberate kick is a foot strike with the same inputs; reuse it.
    foot_actuation = apply_foot_actuation(
        state.ball,
        state.players,
        action,
        safe_actor,
        ball_geometry=ball_geometry,
        config=contact,
        ball_mass_kg=ball_mass_kg,
        struck_velocity=struck,
    )
    deliberate_kick = raw_contact & foot & (~challenge) & foot_actuation.applied
    body_redirect = raw_contact & (head | chest) & (~control_eligible)
    challenge_redirect = raw_contact & challenge & (~control_eligible)
    velocity = jnp.where(
        caught,
        jnp.zeros_like(state.ball.velocity),
        jnp.where(
            parried,
            parried_velocity,
            jnp.where(
                control_eligible,
                touched_velocity,
                jnp.where(
                    body_redirect | challenge_redirect,
                    redirected,
                    jnp.where(
                        deliberate_kick,
                        foot_actuation.ball.velocity,
                        state.ball.velocity,
                    ),
                ),
            ),
        ),
    )
    spin = jnp.where(
        caught,
        jnp.zeros_like(state.ball.spin),
        jnp.where(deliberate_kick, foot_actuation.ball.spin, state.ball.spin),
    )
    ball = state.ball._replace(
        velocity=velocity,
        spin=spin,
        live=jnp.where(caught, False, state.ball.live | raw_contact),
    )

    outcome = jnp.where(
        control_success,
        jnp.where(
            raw_outcome == OUTCOME_INTERCEPTION,
            OUTCOME_INTERCEPTION,
            jnp.where(
                raw_outcome == OUTCOME_TACKLE_WON,
                OUTCOME_TACKLE_WON,
                OUTCOME_TRAP,
            ),
        ),
        jnp.where(
            control_failure | (raw_contact & control_request & head),
            OUTCOME_MISCONTROL,
            raw_outcome,
        ),
    ).astype(jnp.int32)
    deflection = (
        (outcome == OUTCOME_DEFLECTION)
        | (outcome == OUTCOME_MISCONTROL)
        | (outcome == OUTCOME_PARRY)
    )
    deliberate_save = is_goal_threat(
        state,
        roster,
        safe_actor,
        field_half_extent,
        ball=ball_geometry,
        goal=goal_geometry,
        physics=ball_physics,
        frame_physics=goal_frame_physics,
    )
    law11 = jnp.where(
        raw_contact,
        jnp.where(
            deflection,
            LAW11_DEFLECTION_NO_RESET,
            jnp.where(
                deliberate_save,
                LAW11_DELIBERATE_SAVE_NO_RESET,
                LAW11_DELIBERATE_PLAY_RESET,
            ),
        ),
        LAW11_NONE,
    ).astype(jnp.int32)
    result = ContactResult(
        actor=jnp.where(raw_contact, safe_actor, NO_PLAYER).astype(jnp.int32),
        mechanism=jnp.where(raw_contact, mechanism, MECHANISM_NONE).astype(jnp.int32),
        intent=jnp.where(raw_contact, intent, INTENT_MOVE).astype(jnp.int32),
        outcome=jnp.where(raw_contact, outcome, OUTCOME_NONE).astype(jnp.int32),
        restart_kind=jnp.int32(RK_NONE),
        law11_effect=law11,
        kick_applied=deliberate_kick,
        intent_source=jnp.where(
            raw_contact, INTENT_SOURCE_POLICY, INTENT_SOURCE_NONE
        ).astype(jnp.int32),
    )
    last_contact = jax.tree.map(
        lambda new, old: jnp.where(raw_contact, new, old),
        result,
        state.possession.last_contact,
    )
    gains_control = control_success | caught
    loses_control = raw_contact & (~gains_control)
    pressure_reset = loses_control | (
        gains_control & (safe_actor != state.possession.player)
    )
    winner_team = roster.team_id[safe_actor]
    possession = state.possession._replace(
        team=jnp.where(
            gains_control,
            winner_team,
            jnp.where(loses_control, NO_TEAM, state.possession.team),
        ).astype(jnp.int32),
        player=jnp.where(
            gains_control,
            safe_actor,
            jnp.where(loses_control, NO_PLAYER, state.possession.player),
        ).astype(jnp.int32),
        previous_team=jnp.where(
            raw_contact & (state.possession.team != NO_TEAM),
            state.possession.team,
            state.possession.previous_team,
        ).astype(jnp.int32),
        control_ticks=jnp.where(
            gains_control,
            1,
            jnp.where(loses_control, 0, state.possession.control_ticks),
        ).astype(jnp.int32),
        pressure_owner=jnp.where(
            pressure_reset, NO_PLAYER, state.possession.pressure_owner
        ).astype(jnp.int32),
        pressure_actor=jnp.where(
            pressure_reset, NO_PLAYER, state.possession.pressure_actor
        ).astype(jnp.int32),
        pressure_seconds=jnp.where(
            pressure_reset, 0.0, state.possession.pressure_seconds
        ).astype(jnp.float32),
        last_contact=last_contact,
        touch_age_substeps=jnp.where(
            raw_contact, 0, state.possession.touch_age_substeps
        ).astype(jnp.int32),
    )
    contact_ticks = duration_to_ticks(
        response.active_contact_interval_s,
        dt,
        rounding="nearest",
        minimum=1,
        maximum=MAX_INT32_TICKS,
    )
    deliberate_kick_ticks = max(
        contact_ticks,
        duration_to_ticks(
            response.deliberate_kick_contact_lock_s,
            dt,
            rounding="nearest",
            minimum=1,
            maximum=MAX_INT32_TICKS,
        ),
    )
    contact_lock = set_at(state.players.contact_lock_substeps, safe_actor, 
        jnp.where(
            raw_contact,
            jnp.where(deliberate_kick, deliberate_kick_ticks, contact_ticks),
            state.players.contact_lock_substeps[safe_actor],
        )
    )
    # Only challengers whose draw was resolved pay CHALLENGE recovery. One that
    # was not reached, because a teammate's challenge settled the ball first,
    # did not commit to contact.
    challenge_attempt = contest.challenge_resolved
    unresolved_challenge = geometry.challenge_context & (~contest.challenge_resolved)
    lunge_fraction = jnp.clip(
        (geometry.horizontal_extension - contact.carry_radius_m)
        / jnp.maximum(
            contact.challenge_radius_m - contact.carry_radius_m,
            _DIV_EPS,
        ),
        0.0,
        1.0,
    )
    challenge_seconds = (
        response.challenge_recovery_s
        + lunge_fraction * response.max_lunge_extra_recovery_s
    )
    challenge_ticks = jnp.where(
        challenge_seconds > 0.0,
        jnp.maximum(1, jnp.rint(challenge_seconds / dt).astype(jnp.int32)),
        0,
    )
    challenge_recovery = jnp.where(
        challenge_attempt,
        jnp.maximum(
            state.players.challenge_recovery_substeps,
            challenge_ticks,
        ),
        state.players.challenge_recovery_substeps,
    )
    aerial_attempt = geometry.possible & (~unresolved_challenge) & (
        (geometry.mechanism == MECHANISM_HEAD) | geometry.goalkeeper_hand
    )
    standing_height = roster.height
    # Split the goalkeeper's 2 m hand envelope into a standing claim and a full-extension
    # dive. Extension is measured to the near surface, not the ball centre, and a low
    # lateral dive does not skip recovery just because its vertical effort is 0.
    # Hands reach the ball as soon as it enters the envelope (instant reach), so
    # the distance at contact includes ground the keeper would really cover on
    # foot. A dive is only the stretch left after that walk:
    # - a loose ball still coming in: the keeper's distance from its path, less
    #   the distance the keeper could run from rest before the ball's closest
    #   approach (the simulator's own acceleration profile, no new constant);
    # - a stopped ball, or one moving away slower than the keeper can run: no
    #   dive, the keeper walks to it;
    # - a ball moving away faster, or a challenge at a carrier's feet: the
    #   contact distance (the keeper goes to ground even when the ball comes
    #   straight on).
    # This matches how the fitted reach is measured: after the keeper moved.
    to_ball = state.ball.position[None, :2] - state.players.position
    ball_xy_velocity = state.ball.velocity[:2]
    ball_speed_squared = vec.sum_squares(ball_xy_velocity)
    ball_speed = jnp.sqrt(ball_speed_squared)
    along = -vec.dot(to_ball, ball_xy_velocity[None, :])
    loose = ~geometry.challenge_context
    approaching = loose & (ball_speed_squared > jnp.float32(0.25)) & (along > 0.0)
    keeper_max_speed = jnp.asarray(roster.max_speed, jnp.float32)
    walkable = loose & (~approaching) & (ball_speed < keeper_max_speed)
    path_offset = jnp.abs(
        to_ball[:, 0] * ball_xy_velocity[1] - to_ball[:, 1] * ball_xy_velocity[0]
    ) / jnp.sqrt(jnp.maximum(ball_speed_squared, jnp.float32(0.25)))
    time_to_path = jnp.where(
        approaching, along / jnp.maximum(ball_speed_squared, jnp.float32(0.25)), 0.0
    )
    # Distance from rest under a(v) = A0 (1 - v / S0), the locomotion profile.
    s0 = jnp.maximum(
        jnp.float32(player_physics.theoretical_top_speed_ratio) * keeper_max_speed,
        jnp.float32(1.0e-3),
    )
    a0 = jnp.float32(player_physics.forward_acceleration_mps2)
    walk = s0 * (time_to_path - (s0 / a0) * -jnp.expm1(-a0 * time_to_path / s0))
    stretch = jnp.where(
        approaching,
        jnp.maximum(
            path_offset - jnp.asarray(ball_geometry.radius_m, jnp.float32) - walk, 0.0
        ),
        jnp.where(walkable, 0.0, geometry.horizontal_extension),
    )
    goalkeeper_horizontal_effort = jnp.clip(
        (
            jnp.minimum(stretch, geometry.horizontal_extension)
            - jnp.asarray(contact.goalkeeper_standing_radius_m, jnp.float32)
        )
        / jnp.maximum(
            jnp.asarray(
                contact.goalkeeper_radius_m - contact.goalkeeper_standing_radius_m,
                jnp.float32,
            ),
            _DIV_EPS,
        ),
        0.0,
        1.0,
    )
    ball_bottom_height = state.ball.position[2] - jnp.asarray(
        ball_geometry.radius_m, state.ball.position.dtype
    )
    vertical_reach_effort = jnp.clip(
        (ball_bottom_height - standing_height)
        / jnp.maximum(roster.reach_height - standing_height, _DIV_EPS),
        0.0,
        1.0,
    )
    reach_effort = jnp.where(
        geometry.goalkeeper_hand,
        jnp.maximum(goalkeeper_horizontal_effort, vertical_reach_effort),
        vertical_reach_effort,
    )
    aerial_seconds = jnp.where(
        geometry.goalkeeper_hand,
        response.goalkeeper_dive_recovery_s,
        response.aerial_attempt_recovery_s,
    )
    aerial_duration = aerial_seconds * reach_effort
    aerial_ticks = jnp.where(
        aerial_duration > 0.0,
        jnp.maximum(1, jnp.rint(aerial_duration / dt).astype(jnp.int32)),
        0,
    )
    aerial_recovery = jnp.where(
        aerial_attempt & (reach_effort > 0.0),
        jnp.maximum(state.players.aerial_recovery_substeps, aerial_ticks),
        state.players.aerial_recovery_substeps,
    )
    # A lateral dive puts the keeper on the ground; a jump catch lands on the
    # feet. Only the horizontal effort starts the getting-up speed cap.
    dive_duration = response.goalkeeper_dive_ground_s * goalkeeper_horizontal_effort
    dive_ticks = jnp.where(
        dive_duration > 0.0,
        jnp.maximum(1, jnp.rint(dive_duration / dt).astype(jnp.int32)),
        0,
    )
    dive_recovery = jnp.where(
        aerial_attempt & geometry.goalkeeper_hand & (goalkeeper_horizontal_effort > 0.0),
        jnp.maximum(state.players.dive_recovery_substeps, dive_ticks),
        state.players.dive_recovery_substeps,
    )
    old_player = state.possession.player
    old_valid = (old_player >= 0) & (old_player < player_count)
    safe_old = jnp.clip(old_player, 0, player_count - 1)
    # The previous owner has lost the ball even when the opponent's contact only produces a
    # deflection/miscontrol instead of clean control. Checking only gains_control would let
    # this loose-ball path skip the lock and resubmit CONTROL at the next decision. An
    # exit-hysteresis owner taken by an opponent's ordinary CONTROL uses the same semantics.
    lost_to_opponent_contact = (
        raw_contact
        & old_valid
        & (winner_team != state.possession.team)
    )
    loss_ticks = (
        duration_to_ticks(
            response.possession_loss_lock_s,
            dt,
            rounding="nearest",
            minimum=1,
            maximum=MAX_INT32_TICKS,
        )
        if response.possession_loss_lock_s > 0.0
        else 0
    )
    possession_loss_lock = set_at(state.players.possession_loss_lock_substeps, safe_old, 
        jnp.where(
            lost_to_opponent_contact,
            jnp.maximum(
                state.players.possession_loss_lock_substeps[safe_old],
                loss_ticks,
            ),
            state.players.possession_loss_lock_substeps[safe_old],
        )
    )
    window_ticks = loss_ticks + possession_loss_recovery_ticks(response, dt)
    possession_loss_recovery = set_at(state.players.possession_loss_recovery_substeps, safe_old, 
        jnp.where(
            lost_to_opponent_contact & (window_ticks > loss_ticks),
            jnp.maximum(state.players.possession_loss_recovery_substeps[safe_old], window_ticks),
            state.players.possession_loss_recovery_substeps[safe_old],
        )
    )
    safe_offender = jnp.clip(contest.foul_actor, 0, player_count - 1)
    yellow_cards = add_at(state.players.yellow_cards, safe_offender, 
        jnp.where(
            contest.selected & (contest.discipline == DISCIPLINE_YELLOW), 1, 0
        ).astype(jnp.int32)
    )
    yellow = contest.selected & (contest.discipline == DISCIPLINE_YELLOW)
    direct_red = contest.selected & (contest.discipline == DISCIPLINE_RED)
    second_yellow = yellow & (state.players.yellow_cards[safe_offender] >= 1)
    sent_off = set_at(state.players.sent_off, safe_offender, 
        state.players.sent_off[safe_offender] | direct_red | second_yellow
    )
    # Players beaten in an aerial duel cannot touch the ball for the duel window.
    if contest.duel_lock_substeps is not None:
        contact_lock = jnp.maximum(
            contact_lock, contest.duel_lock_substeps.astype(contact_lock.dtype)
        )
    players = state.players._replace(
        contact_lock_substeps=contact_lock,
        challenge_recovery_substeps=challenge_recovery,
        aerial_recovery_substeps=aerial_recovery,
        dive_recovery_substeps=dive_recovery,
        possession_loss_lock_substeps=possession_loss_lock,
        possession_loss_recovery_substeps=possession_loss_recovery,
        yellow_cards=yellow_cards,
        sent_off=sent_off,
    )
    same_released_goalkeeper = (
        state.restart_release.active
        & (state.restart_release.kind == RK_GK_HOLD)
        & (safe_actor == state.restart_release.taker)
    )
    restricted_throw_goalkeeper = (
        state.restart_release.active
        & (state.restart_release.kind == RK_THROWIN)
        & roster.is_goalkeeper[safe_actor]
        & (roster.team_id[safe_actor] == state.restart_release.team)
    )
    preserve_release = same_released_goalkeeper | (
        restricted_throw_goalkeeper & (~deliberate_kick)
    )
    clear_release = raw_contact & (~preserve_release)
    restart_release = state.restart_release._replace(
        active=jnp.where(
            clear_release,
            jnp.bool_(False),
            state.restart_release.active,
        ),
        untouched=jnp.where(
            clear_release,
            jnp.bool_(False),
            state.restart_release.untouched,
        ),
    )
    return ContactResolution(
        state=state._replace(
            ball=ball,
            players=players,
            possession=possession,
            restart_release=restart_release,
        ),
        contact=result,
        contest=contest,
    )


__all__ = [
    "ContactResolution",
    "ContactResponsePhysics",
    "resolve_contact_response",
]


def possession_loss_recovery_ticks(response: "ContactResponsePhysics", dt: float) -> int:
    """Physics substeps of the post-lock recovery window (0 when off)."""
    if response.possession_loss_recovery_s <= 0.0:
        return 0
    return duration_to_ticks(
        response.possession_loss_recovery_s, dt, rounding="nearest", minimum=1, maximum=MAX_INT32_TICKS
    )
