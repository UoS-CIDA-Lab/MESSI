"""Fixed-shape stochastic contest with explicit replay overrides."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from messi.core import vec
from messi.core.action import INTENT_CONTROL, INTENT_PASS, INTENT_SHOOT
from messi.core.constants import (
    DISCIPLINE_NONE,
    DISCIPLINE_RED,
    DISCIPLINE_YELLOW,
    NO_PLAYER,
)
from messi.core.contact import (
    OUTCOME_CATCH,
    OUTCOME_DEFLECTION,
    OUTCOME_FOUL,
    OUTCOME_INTERCEPTION,
    OUTCOME_NONE,
    OUTCOME_PARRY,
    OUTCOME_RELEASE,
    OUTCOME_TACKLE_WON,
    ContactGeometry,
)
from messi.core.numeric import require_float32_representable
from messi.core.pressure import sustained_pressure_logit_bonus
from messi.core.randomness import RandomEvent, event_random_key, validate_prng_key

SAMPLE_CONTEST = -2
_DIV_EPS = 1.0e-9


class ContestOverride(NamedTuple):
    """Scalar replay pin for each stochastic output.

    `SAMPLE_CONTEST` means normal sampling; `winner=NO_PLAYER` forces no contact.
    """

    winner: jax.Array
    outcome: jax.Array
    discipline: jax.Array
    foul_actor: jax.Array | None = None


class ContestResult(NamedTuple):
    selected: jax.Array
    occurred: jax.Array
    actor: jax.Array
    challenger: jax.Array
    outcome: jax.Array
    discipline: jax.Array
    foul_actor: jax.Array
    foul_victim: jax.Array
    offence_position: jax.Array
    override_valid: jax.Array
    # (P,) challengers whose CHALLENGE draw was resolved in this substep.
    challenge_resolved: jax.Array
    # (P,) contact lock in substeps for the players beaten in an aerial duel this substep (0 otherwise).
    duel_lock_substeps: jax.Array | None = None
    # Whether an aerial duel decided this substep (telemetry: receipt aerial_duel_count).
    aerial_duel: jax.Array | None = None
    ground_duel: jax.Array | None = None


@dataclass(frozen=True, slots=True)
class ContestPhysics:
    """Bounded priors for actor selection and conditional outcomes."""

    distance_weight: float = 1.0
    reach_time_weight: float = 1.0
    height_fit_weight: float = 0.55
    possession_weight: float = 0.0
    ball_control_weight: float = 0.3
    temperature: float = 0.66
    # Per resolved challenge draw: clean win (the challenger controls the ball). With
    # tackle_deflection_probability it splits a challenger's ball contact into a clean win and
    # a ball knocked loose: per-draw contact 0.17 + 0.83 x 0.30 = 0.42, of which 0.41 are clean
    # wins. Fitted per duel on replayed real ground-duel geometries.
    tackle_success_probability: float = 0.17
    tackle_success_context_logit_limit: float = 1.10
    sustained_pressure_full_effect_s: float = 2.0
    sustained_pressure_max_clean_win_logit_bonus: float = 0.70
    # Foul probability per resolved challenge draw. Fitted so that the per-duel foul rate on
    # replayed real ground-duel geometries matches real matches, with the dispossession lock
    # and recovery (ContactResponsePhysics.possession_loss_lock_s / _recovery_s) in effect.
    tackle_foul_probability: float = 0.16
    tackle_foul_context_logit_limit: float = math.log(4.0)
    # Share of contest fouls given to the carrier. Foot and arm conduct is latent in MESSI,
    # so the offender is adjudicated separately from the player who submitted CHALLENGE.
    # Charging body fouls add carrier fouls on top; the total carrier share of duel fouls
    # matches real ground duels (about a quarter).
    carrier_foul_share: float = 0.12
    # Duel fouls depend on where the duel is. With the ball in the challenger's own penalty
    # area, defender fouls are rarer and carrier fouls more common, as in real-match event
    # data. The defender-foul and carrier-foul parts of the duel foul probability are scaled
    # by these factors there. 1.0 / 1.0 = location-neutral.
    penalty_area_defender_foul_scale: float = 0.15
    penalty_area_carrier_foul_scale: float = 2.8
    penalty_area_length_m: float = 16.5
    penalty_area_half_width_m: float = 20.16
    # Challenges against a carrier are resolved before the carrier's touch, so
    # these logits only order simultaneous challengers. The shared bonus does not
    # change that order; the goalkeeper term would put a keeper's draw first.
    carrier_challenge_selection_logit_bonus: float = 0.65
    goalkeeper_carrier_selection_extra_logit: float = 0.0
    # Keeper going to ground at a carrier's feet; fitted to real-match event data
    # (README "Contact and fouls").
    goalkeeper_carrier_win_probability: float = 0.75
    goalkeeper_carrier_win_context_logit_limit: float = 0.8
    # Clean win and loose-ball disruption are separate ground-duel outcomes: when the clean
    # win draw fails, the challenger knocks the ball loose with this probability (fitted
    # together with tackle_success_probability above).
    tackle_deflection_probability: float = 0.30
    # Catch (hold) versus parry when a goalkeeper's hands reach a loose ball or
    # shot: logit p = a + b_r * reach + b_z * height + b_t * ln(time since the
    # ball was last touched). Fitted on non-penalty saved shots in real-match event
    # data (reach = lateral offset to the keeper, height = ball z at the save point);
    # ball speed has no residual effect.
    goalkeeper_hold_intercept: float = 2.451
    goalkeeper_hold_reach_logit_per_m: float = -0.677
    goalkeeper_hold_height_logit_per_m: float = -0.794
    goalkeeper_hold_log_time_logit: float = 3.124
    goalkeeper_hold_min_time_s: float = 0.05
    # A goalkeeper winning a CHALLENGE at a carrier's feet holds the ball with
    # sigmoid((midpoint - ball speed) / scale); the time model does not apply
    # because the carrier touches the ball every few substeps. The midpoint gives a
    # hold probability of 0.53 at a 4 m/s dribbled ball, as for real smothers.
    goalkeeper_catch_speed_midpoint_mps: float = 5.2
    goalkeeper_catch_speed_scale_mps: float = 9.9
    card_probability_midpoint: float = 0.1297
    # The card probability is conditioned in logit space on the attacking progress of the
    # foul location and on the elapsed match time. Coefficients fitted to real league data.
    card_attack_progress_logit_weight: float = -1.2860
    card_elapsed_fraction_logit_weight: float = 0.8028
    # Coverage correction applied to the sampled tackle-foul probability, as for body fouls.
    tackle_foul_rare_case_coverage_multiplier: float = 1.15
    direct_red_given_card_probability: float = 0.03125
    # A foul by a player already on a yellow card is carded at this fraction of the card probability
    # (ratio of the card rate for fouls by booked versus unbooked outfield players in real-match
    # event data). 1.0 = off.
    card_probability_booked_scale: float = 0.572
    carry_radius_m: float = 1.1
    challenge_radius_m: float = 1.4
    # Aerial duel (README "Aerial duels"). When a loose ball at chest or head height is within reach of
    # a player and a player of the other team who requested a contact will reach it within the window,
    # the winner is drawn among all of them (Gumbel-max on the logit below) instead of going to the
    # first player the ball enters the reach of. A pending winner touches when he arrives; the others
    # are locked out for the window. Calibrated on replayed real aerial duels: the team that did not
    # play the ball in wins about 60 %. In nearly all real duels both players first reach the ball
    # within 0.1 s of each other. Window 0 disables the duel (single-winner rule).
    aerial_duel_window_s: float = 0.1
    aerial_duel_defending_logit: float = 0.39
    aerial_duel_distance_logit_per_m: float = 1.41
    # A duel ends in a foul by the winner's best-placed rival with this probability (real-match rate).
    # The offender defending his own penalty area takes the referee scale of ground duels.
    aerial_duel_foul_probability: float = 0.04
    # Ground duel (README "Ground duels"): the same draw for a loose ball at foot height, with a bonus for
    # the players already in reach. Fitted by maximum likelihood on contested loose ground balls from
    # real tracking data (an opponent within 1.1 m within 0.12 s of the first player). No ground-duel
    # foul (body-collision fouls still apply). Window 0 disables it.
    ground_duel_window_s: float = 0.12
    ground_duel_in_reach_logit: float = 2.0
    ground_duel_defending_logit: float = 0.4
    ground_duel_distance_logit_per_m: float = 2.8
    ground_duel_foul_probability: float = 0.0

    def __post_init__(self) -> None:
        nonnegative = (
            "distance_weight",
            "reach_time_weight",
            "height_fit_weight",
            "possession_weight",
            "ball_control_weight",
            "tackle_success_context_logit_limit",
            "sustained_pressure_max_clean_win_logit_bonus",
            "tackle_foul_context_logit_limit",
            "carrier_challenge_selection_logit_bonus",
            "goalkeeper_carrier_selection_extra_logit",
            "goalkeeper_carrier_win_context_logit_limit",
            "penalty_area_defender_foul_scale",
            "penalty_area_carrier_foul_scale",
            "aerial_duel_defending_logit",
            "aerial_duel_distance_logit_per_m",
            "ground_duel_in_reach_logit",
            "ground_duel_distance_logit_per_m",
        )
        for name in nonnegative:
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 <= value <= 10.0:
                raise ValueError(f"{name} must be in [0, 10]")
        for name in (
            "tackle_success_probability",
            "tackle_foul_probability",
            "carrier_foul_share",
            "goalkeeper_carrier_win_probability",
            "tackle_deflection_probability",
            "card_probability_midpoint",
            "direct_red_given_card_probability",
            "card_probability_booked_scale",
            "aerial_duel_foul_probability",
            "ground_duel_foul_probability",
        ):
            value = require_float32_representable(name, getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in (
            "temperature",
            "goalkeeper_catch_speed_midpoint_mps",
            "goalkeeper_catch_speed_scale_mps",
            "carry_radius_m",
            "challenge_radius_m",
            "sustained_pressure_full_effect_s",
            "goalkeeper_hold_min_time_s",
            "goalkeeper_hold_log_time_logit",
        ):
            value = require_float32_representable(name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name} must be greater than 0")
        for name in ("temperature", "goalkeeper_catch_speed_scale_mps"):
            represented = np.float32(getattr(self, name))
            if represented < np.finfo(np.float32).tiny:
                raise ValueError(
                    f"{name} must be at least the smallest positive normal float32"
                )
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                reciprocal = np.reciprocal(represented)
            if not np.isfinite(reciprocal):
                raise ValueError(f"{name} must have a finite float32 reciprocal")
        window = require_float32_representable(
            "aerial_duel_window_s", self.aerial_duel_window_s
        )
        if not 0.0 <= window <= 0.5:
            raise ValueError("aerial_duel_window_s must be in [0, 0.5]")
        ground_window = require_float32_representable(
            "ground_duel_window_s", self.ground_duel_window_s
        )
        if not 0.0 <= ground_window <= 0.5:
            raise ValueError("ground_duel_window_s must be in [0, 0.5]")
        ground_side = require_float32_representable(
            "ground_duel_defending_logit", self.ground_duel_defending_logit
        )
        if not -10.0 <= ground_side <= 10.0:
            raise ValueError("ground_duel_defending_logit must be in [-10, 10]")
        if self.challenge_radius_m < self.carry_radius_m:
            raise ValueError("challenge_radius_m must be at least carry_radius_m")
        for name in (
            "tackle_foul_rare_case_coverage_multiplier",
            "card_attack_progress_logit_weight",
            "card_elapsed_fraction_logit_weight",
        ):
            require_float32_representable(name, getattr(self, name))
        if self.tackle_foul_rare_case_coverage_multiplier < 0.0:
            raise ValueError(
                "tackle_foul_rare_case_coverage_multiplier must be non-negative"
            )


_DEFAULT_CONTEST_PHYSICS = ContestPhysics()


def sample_contest_override() -> ContestOverride:
    """Sample every stochastic output, as in a normal forward rollout."""

    return ContestOverride(
        winner=jnp.int32(SAMPLE_CONTEST),
        outcome=jnp.int32(SAMPLE_CONTEST),
        discipline=jnp.int32(SAMPLE_CONTEST),
        foul_actor=jnp.int32(SAMPLE_CONTEST),
    )


def _empty_result(valid: jax.Array, player_count: int) -> ContestResult:
    return ContestResult(
        challenge_resolved=jnp.zeros(player_count, dtype=jnp.bool_),
        selected=jnp.bool_(False),
        occurred=jnp.bool_(False),
        actor=jnp.int32(NO_PLAYER),
        challenger=jnp.int32(NO_PLAYER),
        outcome=jnp.int32(OUTCOME_NONE),
        discipline=jnp.int32(DISCIPLINE_NONE),
        foul_actor=jnp.int32(NO_PLAYER),
        foul_victim=jnp.int32(NO_PLAYER),
        offence_position=jnp.zeros(2, dtype=jnp.float32),
        override_valid=jnp.asarray(valid, dtype=jnp.bool_),
        duel_lock_substeps=jnp.zeros(player_count, dtype=jnp.int32),
        aerial_duel=jnp.bool_(False),
        ground_duel=jnp.bool_(False),
    )


def _contextual_probability(
    reference: float,
    favourable: jax.Array,
    logit_limit: float,
    extra_logit: jax.Array | float = 0.0,
) -> jax.Array:
    dtype = jnp.asarray(favourable).dtype
    raw = jnp.asarray(reference, dtype=dtype)
    bounded = jnp.clip(raw, 1.0e-6, 1.0 - 1.0e-6)
    logit = jnp.log(bounded) - jnp.log1p(-bounded)
    result = jax.nn.sigmoid(
        logit + logit_limit * (2.0 * favourable - 1.0) + extra_logit
    )
    return jnp.where(raw <= 0.0, 0.0, jnp.where(raw >= 1.0, 1.0, result))


def _challenge_success_probability(
    closing: jax.Array,
    rear_alignment: jax.Array,
    lunge: jax.Array,
    control_advantage: jax.Array,
    config: ContestPhysics,
    pressure_logit_bonus: jax.Array | float = 0.0,
) -> jax.Array:
    """Shift the clean-win odds from the neutral tackle_success_probability by posture, reach, speed and skill."""

    favourable = _challenge_success_favourability(
        closing,
        rear_alignment,
        lunge,
        control_advantage,
    )
    return _contextual_probability(
        config.tackle_success_probability,
        favourable,
        config.tackle_success_context_logit_limit,
        pressure_logit_bonus,
    )


def _challenge_success_favourability(
    closing: jax.Array,
    rear_alignment: jax.Array,
    lunge: jax.Array,
    control_advantage: jax.Array,
) -> jax.Array:
    """Turn the favourability of a ground challenge into a bounded score, neutral at 0.5.

    rear_alignment is the dot product of the unit vector from challenger to carrier with
    the carrier's forward direction: -1 is head-on/goal-side, 0 from the side, +1 a chase
    from behind. Position and actual reach are the main priors; excessive closing speed and
    skill difference are secondary terms. With all inputs neutral the score is exactly 0.5.
    """

    controlled_closing = 1.0 - jnp.clip(closing, 0.0, 1.0)
    position = 0.5 * (1.0 - jnp.clip(rear_alignment, -1.0, 1.0))
    reach = 1.0 - jnp.clip(lunge, 0.0, 1.0)
    control = jnp.clip(control_advantage, 0.0, 1.0)
    return (
        jnp.float32(0.15) * controlled_closing
        + jnp.float32(0.35) * position
        + jnp.float32(0.30) * reach
        + jnp.float32(0.20) * control
    )


def _attack_progress(state, roster, actor, field_half_extent):
    """Attacking progress of the foul location in [0, 1].

    ``team_id`` lives in ``RosterState``, not in ``PlayerState``.
    """

    position = state.players.position[actor]
    team = jnp.clip(roster.team_id[actor], 0, state.attack_direction.shape[0] - 1)
    half_length = jnp.asarray(field_half_extent, dtype=position.dtype)[0]
    return jnp.clip(
        0.5
        * (
            position[0]
            * state.attack_direction[team]
            / jnp.maximum(half_length, 1.0e-6)
            + 1.0
        ),
        0.0,
        1.0,
    )


def challenge_card_probability(
    attack_progress,
    regulation_elapsed_fraction,
    *,
    config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS,
):
    """Card risk of a called foul, conditioned on attacking progress and elapsed time.

    Fouls deeper in the offender's own half are carded more often, expressed by a
    negative attacking-progress weight.
    """

    reference = jnp.asarray(config.card_probability_midpoint, jnp.float32)
    bounded = jnp.clip(reference, 1.0e-6, 1.0 - 1.0e-6)
    reference_logit = jnp.log(bounded) - jnp.log1p(-bounded)
    logit = (
        reference_logit
        + jnp.asarray(config.card_attack_progress_logit_weight, jnp.float32)
        * (jnp.clip(attack_progress, 0.0, 1.0) - 0.5)
        + jnp.asarray(config.card_elapsed_fraction_logit_weight, jnp.float32)
        * (jnp.clip(regulation_elapsed_fraction, 0.0, 1.0) - 0.5)
    )
    contextual = jax.nn.sigmoid(logit)
    return jnp.where(
        reference <= 0.0,
        jnp.float32(0.0),
        jnp.where(reference >= 1.0, jnp.float32(1.0), contextual),
    )


def booked_card_scale(state, offender, config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS):
    """Card-probability factor for the offender: ``card_probability_booked_scale`` once the offender holds a yellow."""

    count = state.players.yellow_cards.shape[0]
    booked = state.players.yellow_cards[jnp.clip(jnp.asarray(offender, jnp.int32), 0, count - 1)] >= 1
    return jnp.where(booked, jnp.float32(config.card_probability_booked_scale), jnp.float32(1.0))


def _penalty_area_foul_scales(state, roster, field_half_extent, config: ContestPhysics):
    """[N] defender-foul and carrier-foul scales for each player as a challenger.

    The ball's position decides: inside the penalty area the player's own team defends
    (by the team's attack direction), the duel foul parts take the configured scales."""

    ball = state.ball.position[:2]
    half_length = jnp.asarray(field_half_extent, dtype=ball.dtype)[0]
    team = jnp.clip(roster.team_id, 0, state.attack_direction.shape[0] - 1)
    own_goal_x = -state.attack_direction[team].astype(ball.dtype) * half_length
    in_box = (
        (jnp.abs(ball[0] - own_goal_x) <= jnp.asarray(config.penalty_area_length_m, ball.dtype))
        & (jnp.abs(ball[1]) <= jnp.asarray(config.penalty_area_half_width_m, ball.dtype))
    )
    defender = jnp.where(in_box, jnp.asarray(config.penalty_area_defender_foul_scale, ball.dtype), 1.0)
    carrier = jnp.where(in_box, jnp.asarray(config.penalty_area_carrier_foul_scale, ball.dtype), 1.0)
    return defender, carrier


def _located_carrier_share(defender_scale, carrier_scale, config: ContestPhysics):
    """Carrier's share of a duel foul after the location scales."""

    share = jnp.asarray(config.carrier_foul_share, jnp.float32)
    carrier_part = share * carrier_scale
    return carrier_part / jnp.maximum(carrier_part + (1.0 - share) * defender_scale, 1.0e-6)


def _challenge_samples(
    state,
    roster,
    geometry: ContactGeometry,
    key: jax.Array,
    config: ContestPhysics,
    goalkeeper_sample: jax.Array,
    field_half_extent=(52.5, 34.0),
) -> tuple[jax.Array, jax.Array]:
    """Sample each player's ground and goalkeeper CHALLENGE outcome against the carrier.

    The outcome only matters for players with a challenge context. Each player
    uses its own element of the per-event uniform draws, so simultaneous
    challengers are independent.
    """

    player_count = geometry.possible.shape[0]
    carrier = geometry.verified_carrier
    safe_carrier = jnp.clip(carrier, 0, player_count - 1)
    actor_to_carrier = (
        state.players.position[safe_carrier][None, :] - state.players.position
    )
    separation = vec.norm(actor_to_carrier)[..., None]
    approach = actor_to_carrier / jnp.maximum(separation, _DIV_EPS)
    relative_velocity = (
        state.players.velocity - state.players.velocity[safe_carrier][None, :]
    )
    closing = jnp.clip(
        jnp.maximum(vec.dot(relative_velocity, approach), 0.0)
        / jnp.maximum(roster.max_speed + roster.max_speed[safe_carrier], _DIV_EPS),
        0.0,
        1.0,
    )
    carrier_forward = state.players.body_forward[safe_carrier]
    carrier_forward = carrier_forward / jnp.maximum(
        vec.norm(carrier_forward), _DIV_EPS
    )
    rear_alignment = jnp.clip(
        vec.dot(approach, carrier_forward[None, :]), -1.0, 1.0
    )
    rear_risk = jnp.clip(rear_alignment, 0.0, 1.0)
    lunge = jnp.clip(
        (geometry.horizontal_extension - config.carry_radius_m)
        / jnp.maximum(config.challenge_radius_m - config.carry_radius_m, _DIV_EPS),
        0.0,
        1.0,
    )
    control_advantage = jnp.clip(
        0.5 + 0.5 * (roster.ball_control - roster.ball_control[safe_carrier]),
        0.0,
        1.0,
    )
    pressure_bonus = sustained_pressure_logit_bonus(
        state.possession,
        jnp.arange(player_count, dtype=jnp.int32),
        carrier,
        maximum_seconds=config.sustained_pressure_full_effect_s,
        maximum_bonus=config.sustained_pressure_max_clean_win_logit_bonus,
    ) * (rear_alignment <= 0.0)
    success_probability = _challenge_success_probability(
        closing,
        rear_alignment,
        lunge,
        control_advantage,
        config,
        pressure_bonus,
    )
    goalkeeper_carrier_win_probability = _contextual_probability(
        config.goalkeeper_carrier_win_probability,
        0.5 * (1.0 - lunge) + 0.5 * (1.0 - rear_risk),
        config.goalkeeper_carrier_win_context_logit_limit,
        pressure_bonus,
    )
    foul_probability = jnp.clip(
        _contextual_probability(
            config.tackle_foul_probability,
            (closing + rear_risk + lunge) / 3.0,
            config.tackle_foul_context_logit_limit,
        )
        * jnp.asarray(config.tackle_foul_rare_case_coverage_multiplier, jnp.float32),
        0.0,
        1.0,
    )
    # Location: scale the defender and carrier parts of the foul (identity outside the
    # challenger's own penalty area).
    defender_scale, carrier_scale = _penalty_area_foul_scales(
        state, roster, field_half_extent, config
    )
    share = jnp.asarray(config.carrier_foul_share, jnp.float32)
    foul_probability = jnp.clip(
        foul_probability * (share * carrier_scale + (1.0 - share) * defender_scale), 0.0, 1.0
    )
    shape = (player_count,)
    foul = (
        jax.random.uniform(event_random_key(key, RandomEvent.CONTEST_FOUL), shape)
        < foul_probability
    )
    success_draw = jax.random.uniform(
        event_random_key(key, RandomEvent.CONTEST_SUCCESS), shape
    )
    deflection = (
        jax.random.uniform(event_random_key(key, RandomEvent.CONTEST_DEFLECTION), shape)
        < config.tackle_deflection_probability
    )
    field = jnp.where(
        foul,
        OUTCOME_FOUL,
        jnp.where(
            success_draw < success_probability,
            OUTCOME_TACKLE_WON,
            jnp.where(deflection, OUTCOME_DEFLECTION, OUTCOME_NONE),
        ),
    ).astype(jnp.int32)
    goalkeeper = jnp.where(
        foul,
        OUTCOME_FOUL,
        jnp.where(
            success_draw < goalkeeper_carrier_win_probability,
            goalkeeper_sample,
            OUTCOME_NONE,
        ),
    ).astype(jnp.int32)
    return field, goalkeeper


def goalkeeper_hold_probability(
    reach_m: jax.Array,
    ball_height_m: jax.Array,
    touch_age_substeps: jax.Array,
    *,
    dt: float,
    config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS,
) -> jax.Array:
    """Probability that a goalkeeper's hands hold (catch) a loose ball or shot.

    ``reach_m`` is the keeper's horizontal distance from the ball's path,
    ``touch_age_substeps`` the physics substeps from the last touch to the ball's
    arrival at the keeper. See the coefficient comments on :class:`ContestPhysics`.
    """

    touch_time = jnp.maximum(
        jnp.asarray(touch_age_substeps, jnp.float32) * jnp.float32(dt),
        jnp.float32(config.goalkeeper_hold_min_time_s),
    )
    logit = (
        jnp.float32(config.goalkeeper_hold_intercept)
        + jnp.float32(config.goalkeeper_hold_reach_logit_per_m) * reach_m
        + jnp.float32(config.goalkeeper_hold_height_logit_per_m) * ball_height_m
        + jnp.float32(config.goalkeeper_hold_log_time_logit) * jnp.log(touch_time)
    )
    return jax.nn.sigmoid(logit)


def _loose_ball_duel(state, roster, geometry, key, candidate, ordinary_candidates, challengers,
                     config: ContestPhysics, field_half_extent, dt, *, band, now, pending, closest, window,
                     defending_logit, distance_logit, in_reach_logit, foul_probability, winner_event,
                     foul_event):
    """Duel for a loose ball among the candidates in one height band and the opponents arriving within
    the window (aerial: chest/head, ground: foot).

    Returns (duel, winner, foul, offender, lock): whether a duel decides this substep, the drawn
    winner (possibly a pending player not yet in reach), whether it ends in a foul, the offender, and
    the (P,) contact lock in substeps for the beaten players. Every draw uses a named random address
    folded from the substep key, so a seed reproduces it."""

    player_count = candidate.shape[0]
    none = (
        jnp.bool_(False), jnp.int32(NO_PLAYER), jnp.bool_(False), jnp.int32(NO_PLAYER),
        jnp.zeros(player_count, jnp.int32),
    )
    if window <= 0.0 or now is None:
        return none
    team = roster.team_id
    band_now = ordinary_candidates & now
    contestants = band_now | (pending & state.players.active)
    first = jnp.argmax(contestants)
    duel = (
        jnp.any(band_now)
        & (~jnp.any(ordinary_candidates & (~now)))
        & (~jnp.any(challengers))
        & (~jnp.any(candidate & geometry.goalkeeper_hand))
        & (geometry.verified_carrier == NO_PLAYER)
        & jnp.any(contestants & (team != team[first]))
    )
    last = state.possession.last_contact.actor
    last_valid = (last >= 0) & (last < player_count)
    last_team = team[jnp.clip(last, 0, player_count - 1)]
    defending = last_valid & (team != last_team)
    logit = (
        jnp.float32(defending_logit) * defending.astype(jnp.float32)
        - jnp.float32(distance_logit) * closest
        + jnp.float32(in_reach_logit) * band_now.astype(jnp.float32)
    )
    perturbed = jnp.where(
        contestants,
        logit + jax.random.gumbel(event_random_key(key, winner_event), (player_count,), jnp.float32),
        -jnp.inf,
    )
    winner = jnp.argmax(perturbed).astype(jnp.int32)
    rivals = contestants & (team != team[winner])
    offender = jnp.argmax(jnp.where(rivals, perturbed, -jnp.inf)).astype(jnp.int32)
    defender_scale, _ = _penalty_area_foul_scales(state, roster, field_half_extent, config)
    foul = duel & (
        jax.random.uniform(event_random_key(key, foul_event))
        < jnp.float32(foul_probability) * defender_scale[offender]
    )
    ticks = max(1, int(round(window / dt)))
    index = jnp.arange(player_count)
    lock = jnp.where(duel & contestants & (index != winner), ticks, 0).astype(jnp.int32)
    return duel, winner, foul, offender, lock


def _duels(state, roster, geometry, key, candidate, ordinary_candidates, challengers,
           config: ContestPhysics, field_half_extent, dt):
    """Aerial and ground duels; their candidate bands exclude each other, so at most one decides."""

    common = (state, roster, geometry, key, candidate, ordinary_candidates, challengers, config,
              field_half_extent, dt)
    aerial = _loose_ball_duel(
        *common, band="aerial", now=geometry.aerial_candidate, pending=geometry.aerial_pending,
        closest=geometry.aerial_closest_m, window=config.aerial_duel_window_s,
        defending_logit=config.aerial_duel_defending_logit,
        distance_logit=config.aerial_duel_distance_logit_per_m, in_reach_logit=0.0,
        foul_probability=config.aerial_duel_foul_probability,
        winner_event=RandomEvent.AERIAL_DUEL_WINNER, foul_event=RandomEvent.AERIAL_DUEL_FOUL)
    ground = _loose_ball_duel(
        *common, band="ground", now=geometry.ground_candidate, pending=geometry.ground_pending,
        closest=geometry.ground_closest_m, window=config.ground_duel_window_s,
        defending_logit=config.ground_duel_defending_logit,
        distance_logit=config.ground_duel_distance_logit_per_m,
        in_reach_logit=config.ground_duel_in_reach_logit,
        foul_probability=config.ground_duel_foul_probability,
        winner_event=RandomEvent.GROUND_DUEL_WINNER, foul_event=RandomEvent.GROUND_DUEL_FOUL)
    picked = tuple(jnp.where(aerial[0], a, g) for a, g in zip(aerial, ground))
    return picked + (aerial[0], ground[0])


def _resolve_contest(
    state,
    roster,
    geometry: ContactGeometry,
    key: jax.Array,
    override: ContestOverride | None,
    *,
    regulation_elapsed_fraction: jax.Array = 0.0,
    field_half_extent=(52.5, 34.0),
    config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS,
    dt: float = 1.0 / 80.0,
) -> ContestResult:
    """Select an eligible actor and a context-compatible outcome.

    An override replaces only random results; it cannot create eligibility, a challenge
    context or a goalkeeper gate. `override_valid=False` means the requested replay was
    incompatible with the current physical context.
    """

    validate_prng_key(key, name="key")
    candidate = jnp.asarray(geometry.possible, dtype=jnp.bool_) & state.players.active
    if override is not None:
        override = ContestOverride(
            winner=jnp.asarray(override.winner, dtype=jnp.int32),
            outcome=jnp.asarray(override.outcome, dtype=jnp.int32),
            discipline=jnp.asarray(override.discipline, dtype=jnp.int32),
            foul_actor=(
                None if override.foul_actor is None
                else jnp.asarray(override.foul_actor, dtype=jnp.int32)
            ),
        )
    any_candidate = jnp.any(candidate)

    def active(_: None) -> ContestResult:
        distance = geometry.distance
        time_to_reach = distance / jnp.maximum(roster.max_speed, _DIV_EPS)
        height_fit = jnp.clip(
            1.0 - state.ball.position[2] / jnp.maximum(roster.reach_height, _DIV_EPS),
            0.0,
            1.0,
        )
        possession_side = (
            (state.possession.team >= 0) & (roster.team_id == state.possession.team)
        ).astype(distance.dtype)
        raw_score = (
            -config.distance_weight * distance
            - config.reach_time_weight * time_to_reach
            + config.height_fit_weight * height_fit
            + config.possession_weight * possession_side
            + config.ball_control_weight * roster.ball_control
        )
        selection_bonus = jnp.where(
            geometry.challenge_context,
            jnp.asarray(config.carrier_challenge_selection_logit_bonus, raw_score.dtype),
            jnp.asarray(0.0, raw_score.dtype),
        )
        selection_bonus = selection_bonus + jnp.where(
            geometry.challenge_context & geometry.goalkeeper_hand,
            jnp.asarray(config.goalkeeper_carrier_selection_extra_logit, raw_score.dtype),
            jnp.asarray(0.0, raw_score.dtype),
        )
        score = raw_score / config.temperature + selection_bonus
        # Normal settings use the plain score. Only for an extremely small temperature is
        # the common eligible maximum subtracted first, keeping the Gumbel-max ranking finite.
        needs_centering = jnp.any(candidate & (~jnp.isfinite(score)))
        eligible_max = jnp.max(jnp.where(candidate, raw_score, -jnp.inf))
        centered_score = (raw_score - eligible_max) / config.temperature + selection_bonus
        selection_score = jnp.where(needs_centering, centered_score, score)
        winner_key = event_random_key(key, RandomEvent.CONTEST_WINNER)
        perturbed = jnp.where(
            candidate,
            selection_score
            + jax.random.gumbel(
                winner_key, selection_score.shape, dtype=selection_score.dtype
            ),
            -jnp.inf,
        )

        horizontal_speed = vec.norm(state.ball.velocity[:2])
        catch_probability = jax.nn.sigmoid(
            (config.goalkeeper_catch_speed_midpoint_mps - horizontal_speed)
            / config.goalkeeper_catch_speed_scale_mps
        )
        outcome_key = event_random_key(key, RandomEvent.CONTEST_OUTCOME)
        outcome_draw = jax.random.uniform(outcome_key)
        goalkeeper_sample = jnp.where(
            outcome_draw < catch_probability,
            OUTCOME_CATCH,
            OUTCOME_PARRY,
        )
        player_count = candidate.shape[0]
        carrier = geometry.verified_carrier
        safe_carrier = jnp.clip(carrier, 0, player_count - 1)
        field_challenge_samples, goalkeeper_challenge_samples = _challenge_samples(
            state, roster, geometry, key, config, goalkeeper_sample, field_half_extent
        )

        # A CHALLENGE against a verified carrier is resolved before the carrier's
        # own touch. Every eligible challenger gets an independent draw, in a
        # Gumbel-perturbed order, until one changes the ball (foul, tackle,
        # deflection, catch, or parry). Only when all fail does the carrier side's
        # ordinary touch take the substep. Loose-ball races stay single-winner.
        challengers = candidate & geometry.challenge_context
        ordinary_candidates = candidate & (~geometry.challenge_context)
        player_challenge_samples = jnp.where(
            geometry.goalkeeper_hand,
            goalkeeper_challenge_samples,
            field_challenge_samples,
        )
        index = jnp.arange(player_count, dtype=jnp.int32)
        challenger_order = jnp.where(challengers, perturbed, -jnp.inf)
        ahead = challengers[None, :] & (
            (challenger_order[None, :] > challenger_order[:, None])
            | (
                (challenger_order[None, :] == challenger_order[:, None])
                & (index[None, :] < index[:, None])
            )
        )
        challenge_rank = jnp.sum(ahead, axis=1, dtype=jnp.int32)
        unranked = jnp.int32(player_count + 1)
        decisive = challengers & (player_challenge_samples != OUTCOME_NONE)
        first_decisive = jnp.argmin(
            jnp.where(decisive, challenge_rank, unranked)
        ).astype(jnp.int32)
        first_challenger = jnp.argmin(
            jnp.where(challengers, challenge_rank, unranked)
        ).astype(jnp.int32)
        ordinary_winner = jnp.argmax(
            jnp.where(ordinary_candidates, perturbed, -jnp.inf)
        ).astype(jnp.int32)
        sampled_actor = jnp.where(
            jnp.any(decisive),
            first_decisive,
            jnp.where(jnp.any(ordinary_candidates), ordinary_winner, first_challenger),
        ).astype(jnp.int32)
        duel, duel_winner, duel_foul, duel_offender, duel_lock, aerial_duel, ground_duel = _duels(
            state, roster, geometry, key, candidate, ordinary_candidates, challengers,
            config, field_half_extent, dt,
        )
        if override is not None:
            plain_sample = (override.winner == SAMPLE_CONTEST) & (
                override.outcome == SAMPLE_CONTEST
            )
            duel = duel & plain_sample
            aerial_duel = aerial_duel & plain_sample
            ground_duel = ground_duel & plain_sample
            duel_foul = duel_foul & plain_sample
            duel_lock = jnp.where(plain_sample, duel_lock, 0)
        duel_now = candidate[jnp.clip(duel_winner, 0, candidate.shape[0] - 1)]
        sampled_actor = jnp.where(
            duel,
            jnp.where(duel_now | duel_foul, duel_winner, NO_PLAYER),
            sampled_actor,
        ).astype(jnp.int32)
        if override is None:
            winner_valid = jnp.bool_(True)
            actor = sampled_actor
        else:
            request_sample = override.winner == SAMPLE_CONTEST
            request_none = override.winner == NO_PLAYER
            safe_forced = jnp.clip(override.winner, 0, candidate.shape[0] - 1)
            forced_eligible = (
                (override.winner >= 0)
                & (override.winner < candidate.shape[0])
                & candidate[safe_forced]
            )
            winner_valid = request_sample | request_none | forced_eligible
            actor = jnp.where(
                request_sample,
                sampled_actor,
                jnp.where(forced_eligible, override.winner, NO_PLAYER),
            ).astype(jnp.int32)
        selected = actor != NO_PLAYER
        safe_actor = jnp.clip(actor, 0, candidate.shape[0] - 1)
        goalkeeper = selected & geometry.goalkeeper_hand[safe_actor]
        challenge = selected & geometry.challenge_context[safe_actor]

        last_actor = state.possession.last_contact.actor
        last_valid = (last_actor >= 0) & (last_actor < candidate.shape[0])
        safe_last = jnp.clip(last_actor, 0, candidate.shape[0] - 1)
        last_release = (
            last_valid
            & (state.possession.last_contact.outcome == OUTCOME_RELEASE)
            & (
                (state.possession.last_contact.intent == INTENT_PASS)
                | (state.possession.last_contact.intent == INTENT_SHOOT)
            )
        )
        interception = (
            selected
            & (geometry.requested_intent[safe_actor] == INTENT_CONTROL)
            & (state.possession.player == NO_PLAYER)
            & last_release
            & (roster.team_id[safe_actor] != roster.team_id[safe_last])
            & (state.possession.last_contact.actor != safe_actor)
            & (state.ball.live)
            & (state.ball.velocity @ state.ball.velocity > 1.0e-6)
            & (state.possession.last_contact.outcome == OUTCOME_RELEASE)
            & (state.players.active[safe_actor])
            & (geometry.mechanism[safe_actor] != 0)
            & (state.possession.last_contact.actor != NO_PLAYER)
            & (state.possession.last_contact.intent != INTENT_CONTROL)
        )

        challenge_sample = field_challenge_samples[safe_actor]
        goalkeeper_challenge_sample = goalkeeper_challenge_samples[safe_actor]
        # Loose ball or shot reaching the goalkeeper's hands: hold probability
        # from reach, ball height and the time since the ball was last touched.
        # The offset is the keeper's distance from the ball's horizontal path, and
        # the time runs from the last touch to the ball's closest approach, because
        # hands reach the ball up to 2 m out.
        to_ball = state.ball.position[:2] - state.players.position[safe_actor]
        ball_xy_velocity = state.ball.velocity[:2]
        speed_squared = vec.sum_squares(ball_xy_velocity)
        moving = speed_squared > jnp.float32(0.25)
        safe_speed_squared = jnp.where(moving, speed_squared, 1.0)
        along = -vec.dot(to_ball, ball_xy_velocity)
        path_offset = jnp.where(
            moving,
            jnp.abs(to_ball[0] * ball_xy_velocity[1] - to_ball[1] * ball_xy_velocity[0])
            / jnp.sqrt(safe_speed_squared),
            geometry.distance[safe_actor],
        )
        arrival_substeps = jnp.where(
            moving, jnp.maximum(along, 0.0) / safe_speed_squared / jnp.float32(dt), 0.0
        )
        hold_probability = goalkeeper_hold_probability(
            path_offset,
            state.ball.position[2],
            state.possession.touch_age_substeps.astype(jnp.float32) + arrival_substeps,
            dt=dt,
            config=config,
        )
        goalkeeper_loose_sample = jnp.where(
            outcome_draw < hold_probability, OUTCOME_CATCH, OUTCOME_PARRY
        )
        ordinary =jnp.where(interception, OUTCOME_INTERCEPTION, OUTCOME_RELEASE)
        sampled_outcome = jnp.where(
            goalkeeper,
            jnp.where(challenge, goalkeeper_challenge_sample, goalkeeper_loose_sample),
            jnp.where(challenge, challenge_sample, ordinary),
        ).astype(jnp.int32)

        sampled_outcome = jnp.where(duel_foul, OUTCOME_FOUL, sampled_outcome).astype(
            jnp.int32
        )
        if override is None:
            outcome_valid = jnp.bool_(True)
            outcome = jnp.where(selected, sampled_outcome, OUTCOME_NONE).astype(
                jnp.int32
            )
        else:
            outcome_requested = override.outcome != SAMPLE_CONTEST
            goalkeeper_compatible = (
                (override.outcome == OUTCOME_CATCH)
                | (override.outcome == OUTCOME_PARRY)
                | (
                    challenge
                    & ((override.outcome == OUTCOME_NONE) | (override.outcome == OUTCOME_FOUL))
                )
            )
            challenge_compatible = (
                (override.outcome == OUTCOME_NONE)
                | (override.outcome == OUTCOME_TACKLE_WON)
                | (override.outcome == OUTCOME_DEFLECTION)
                | (override.outcome == OUTCOME_FOUL)
            )
            ordinary_compatible = override.outcome == ordinary
            selected_compatible = jnp.where(
                goalkeeper,
                goalkeeper_compatible,
                jnp.where(challenge, challenge_compatible, ordinary_compatible),
            )
            no_actor_compatible = override.outcome == OUTCOME_NONE
            outcome_compatible = jnp.where(
                selected, selected_compatible, no_actor_compatible
            )
            outcome_valid = (~outcome_requested) | outcome_compatible
            outcome = jnp.where(
                selected,
                jnp.where(
                    outcome_requested & outcome_compatible,
                    override.outcome,
                    sampled_outcome,
                ),
                OUTCOME_NONE,
            ).astype(jnp.int32)

        foul_realized = selected & (outcome == OUTCOME_FOUL)
        located_carrier_share = _located_carrier_share(
            *_penalty_area_foul_scales(state, roster, field_half_extent, config), config
        )
        carrier_can_offend = (
            challenge
            & (carrier >= 0)
            & (carrier < candidate.shape[0])
            & state.players.active[safe_carrier]
            & (roster.team_id[safe_carrier] != roster.team_id[safe_actor])
        )
        carrier_offends = (
            foul_realized
            & carrier_can_offend
            & (jax.random.uniform(event_random_key(
                key, RandomEvent.CONTEST_FOUL_ACTOR
            )) < located_carrier_share[safe_actor])
        )
        sampled_foul_actor = jnp.where(
            duel_foul, duel_offender, jnp.where(carrier_offends, carrier, actor)
        )
        if override is None or override.foul_actor is None:
            foul_actor_valid = jnp.bool_(True)
            foul_actor = sampled_foul_actor
        else:
            foul_actor_requested = override.foul_actor != SAMPLE_CONTEST
            foul_actor_compatible = jnp.where(
                foul_realized,
                (override.foul_actor == actor)
                | ((override.foul_actor == carrier) & carrier_can_offend),
                override.foul_actor == NO_PLAYER,
            )
            foul_actor_valid = (~foul_actor_requested) | foul_actor_compatible
            foul_actor = jnp.where(
                foul_actor_requested & foul_actor_compatible,
                override.foul_actor,
                sampled_foul_actor,
            )
        foul_victim = jnp.where(
            duel_foul, actor, jnp.where(foul_actor == carrier, actor, carrier)
        )
        card_probability = challenge_card_probability(
            _attack_progress(
                state, roster,
                jnp.clip(foul_actor, 0, candidate.shape[0] - 1),
                field_half_extent,
            ),
            regulation_elapsed_fraction,
            config=config,
        ) * booked_card_scale(state, foul_actor, config)
        carded = (
            jax.random.uniform(event_random_key(key, RandomEvent.CONTEST_CARD))
            < card_probability
        )
        direct_red = carded & (
            jax.random.uniform(event_random_key(key, RandomEvent.CONTEST_CARD_COLOUR))
            < config.direct_red_given_card_probability
        )
        sampled_discipline = jnp.where(
            outcome == OUTCOME_FOUL,
            jnp.where(
                direct_red,
                DISCIPLINE_RED,
                jnp.where(carded, DISCIPLINE_YELLOW, DISCIPLINE_NONE),
            ),
            DISCIPLINE_NONE,
        ).astype(jnp.int32)
        if override is None:
            discipline_valid = jnp.bool_(True)
            discipline = sampled_discipline
        else:
            discipline_requested = override.discipline != SAMPLE_CONTEST
            discipline_compatible = jnp.where(
                outcome == OUTCOME_FOUL,
                (override.discipline == DISCIPLINE_NONE)
                | (override.discipline == DISCIPLINE_YELLOW)
                | (override.discipline == DISCIPLINE_RED),
                override.discipline == DISCIPLINE_NONE,
            )
            discipline_valid = (~discipline_requested) | discipline_compatible
            discipline = jnp.where(
                discipline_requested & discipline_compatible,
                override.discipline,
                sampled_discipline,
            ).astype(jnp.int32)
        offence_position = 0.5 * (
            state.players.position[safe_actor]
            + state.players.position[
                jnp.where(duel_foul, jnp.clip(duel_offender, 0, player_count - 1), safe_carrier)
            ]
        )
        # Challengers whose draw was used: up to the decisive one, or all of them
        # when every challenge failed and the carrier side touched instead.
        challenge_resolved = challengers & jnp.where(
            challenge & (outcome != OUTCOME_NONE),
            challenge_rank <= challenge_rank[safe_actor],
            selected,
        )
        accepted = ContestResult(
            selected=selected,
            occurred=selected & (outcome != OUTCOME_NONE),
            actor=jnp.where(selected, actor, NO_PLAYER).astype(jnp.int32),
            challenger=jnp.where(challenge, actor, NO_PLAYER).astype(jnp.int32),
            outcome=outcome,
            discipline=discipline,
            foul_actor=jnp.where(foul_realized, foul_actor, NO_PLAYER).astype(jnp.int32),
            foul_victim=jnp.where(foul_realized, foul_victim, NO_PLAYER).astype(jnp.int32),
            offence_position=jnp.where(
                foul_realized, offence_position, jnp.zeros_like(offence_position)
            ),
            override_valid=(winner_valid & outcome_valid & discipline_valid
                            & foul_actor_valid),
            challenge_resolved=challenge_resolved,
            duel_lock_substeps=duel_lock,
            aerial_duel=aerial_duel,
            ground_duel=ground_duel,
        )
        if override is None:
            return accepted
        valid = accepted.override_valid
        # A rejected replay applies no outcome, but every submitted challenge
        # still pays its attempt recovery, independent of the random key.
        rejected = _empty_result(jnp.bool_(False), player_count)._replace(
            challenge_resolved=challengers
        )
        return jax.tree.map(
            lambda accepted_leaf, rejected_leaf: jnp.where(
                valid, accepted_leaf, rejected_leaf
            ),
            accepted,
            rejected,
        )

    if override is None:
        no_candidate_valid = jnp.bool_(True)
    else:
        no_candidate_valid = (
            ((override.winner == SAMPLE_CONTEST) | (override.winner == NO_PLAYER))
            & (
                (override.outcome == SAMPLE_CONTEST)
                | (override.outcome == OUTCOME_NONE)
            )
            & (
                (override.discipline == SAMPLE_CONTEST)
                | (override.discipline == DISCIPLINE_NONE)
            )
            & (
                jnp.bool_(True) if override.foul_actor is None
                else ((override.foul_actor == SAMPLE_CONTEST)
                      | (override.foul_actor == NO_PLAYER))
            )
        )
    return jax.lax.cond(
        any_candidate,
        active,
        lambda _: _empty_result(no_candidate_valid, candidate.shape[0]),
        operand=None,
    )


def resolve_contest_sample(
    state,
    roster,
    geometry: ContactGeometry,
    key: jax.Array,
    *,
    regulation_elapsed_fraction: jax.Array = 0.0,
    field_half_extent=(52.5, 34.0),
    config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS,
    dt: float = 1.0 / 80.0,
) -> ContestResult:
    """Contest for normal training, without override inputs or validation."""

    return _resolve_contest(
        state,
        roster,
        geometry,
        key,
        None,
        regulation_elapsed_fraction=regulation_elapsed_fraction,
        field_half_extent=field_half_extent,
        config=config,
        dt=dt,
    )


def resolve_contest(
    state,
    roster,
    geometry: ContactGeometry,
    key: jax.Array,
    override: ContestOverride,
    *,
    regulation_elapsed_fraction: jax.Array = 0.0,
    field_half_extent=(52.5, 34.0),
    config: ContestPhysics = _DEFAULT_CONTEST_PHYSICS,
    dt: float = 1.0 / 80.0,
) -> ContestResult:
    """Contest that validates and applies a replay override."""

    return _resolve_contest(
        state,
        roster,
        geometry,
        key,
        override,
        regulation_elapsed_fraction=regulation_elapsed_fraction,
        field_half_extent=field_half_extent,
        config=config,
        dt=dt,
    )


__all__ = [
    "goalkeeper_hold_probability",
    "SAMPLE_CONTEST",
    "ContestOverride",
    "ContestPhysics",
    "ContestResult",
    "resolve_contest",
    "resolve_contest_sample",
    "sample_contest_override",
]
