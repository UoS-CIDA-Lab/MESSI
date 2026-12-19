"""Static configuration of the flow policy (a stateful layer over its rule engine)."""

from __future__ import annotations

from dataclasses import dataclass

import jax

from messi.policies.flow.engine.rule_config import DEFAULT_RULE_POLICY_CONFIG, RulePolicyConfig

# Candidate offsets (team frame, metres) around a player's lane base for the attacking off-ball choice.
# Ahead (+x), back, both sides, wide, and two deeper diagonal pockets.
SPACE_OFFSETS = (
    (0.0, 0.0), (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (0.0, -6.0), (12.0, 0.0), (8.0, 6.0),
    (8.0, -6.0), (-5.0, 8.0), (-5.0, -8.0), (16.0, 0.0), (3.0, 12.0), (3.0, -12.0),
)


@jax.tree_util.register_static
@dataclass(frozen=True, slots=True)
class FlowPolicyConfig:
    rule: RulePolicyConfig = DEFAULT_RULE_POLICY_CONFIG

    # --- attacking off-ball (space creation) ---
    attack_spaces: bool = True            # replace the rule's attacking shape movement
    # lane base x = ball x * follow + (anchor x - reference) * depth scale: forwards (anchor 15) ahead of the
    # ball, centre-backs (anchor -34) behind it; then capped at the offside line.
    attack_follow_ball: float = 1.0
    attack_reference_x: float = -20.0
    attack_depth_scale: float = 0.5
    attack_width_scale: float = 1.0
    attack_ball_y_follow: float = 0.2
    offside_margin_m: float = 0.7
    opponent_speed_mps: float = 7.0
    opponent_reaction_s: float = 0.3
    own_speed_fraction: float = 0.8
    weight_open: float = 1.5
    weight_lane: float = 0.8
    weight_value: float = 2.0
    weight_spacing: float = 1.0
    spacing_radius_m: float = 10.0
    weight_move: float = 0.3
    move_cost_m: float = 25.0
    weight_lane_prior: float = 0.6
    lane_prior_m: float = 20.0
    ball_crowd_m: float = 6.0
    weight_ball_crowd: float = 1.0
    # Penalty on candidates behind the lane base x: weight x (base x - candidate x)_+ / behind_base_m. Without it the
    # stay-where-you-are candidate (no move cost, far from opponents) wins, and back and midfield players stay
    # far behind the ball when the team has it in the opponent half; 0 = off.
    weight_behind_base: float = 2.0
    behind_base_m: float = 10.0
    # Exponential smoothing of the flow movement spot per control tick (1 = none): a re-chosen spot glides
    # instead of jumping, so the player does not stop and restart (speed gains drive the short reserve).
    spot_smoothing: float = 0.1
    # A held attacking spot moves with its lane base (the ball) instead of staying where it was chosen; the spot
    # is stored with the base it was chosen against (memory player_float[:, 6:8]).
    commit_follows_base: bool = False
    # Lane base ball x of the team in possession: jumps forward with the ball but drops back at most this fast
    # (m/s), so the shape holds its height while the ball is recycled; reset when possession changes. None = the
    # ball x itself. Memory team_float[t, 0] / team_int[t, 7].
    line_retreat_mps: float | None = None
    # Calm-movement speed cap for attacking off-ball players whose spot is ahead of them (None = cruise_mps).
    attack_cruise_mps: float | None = None
    commit_ticks: int = 20                # hold a chosen spot for commit_ticks + (slot * 3 mod 8) ticks
    arrive_s: float = 1.6                 # off-ball pace: cover the distance to the spot in this time
    jog_power: float = 0.7                # legacy power cap (pacing off); with pacing the cruise speed below
    sprint_distance_m: float = 15.0       # a spot farther than this is urgent (no cruise cap, no smoothing)

    # --- depth: one forward holds the last line and times runs in behind ---
    depth_runner: bool = True
    depth_min_anchor_x: float = 5.0       # eligible: free attackers whose formation anchor x is at least this
    depth_takes_rule_runs: bool = False   # ... also forwards the rule sends on its through (line) runs
    run_carrier_space_m: float = 4.0      # a run starts when the team-mate on the ball has this much room
    run_min_ball_x: float = -15.0
    run_max_line_gap_m: float = 5.0       # ... and the holder is within this of the line
    run_depth_m: float = 10.0             # run spot: this far beyond the line,
    run_y_scale: float = 0.6              # ... lane y pulled toward the goal centre
    run_ticks: int = 25
    run_cooldown_ticks: int = 30
    run_min_short: float = 0.6            # anaerobic reserve needed to start a run

    # --- pacing (stamina management) for the movement the flow layer sets ---
    pacing: bool = True
    cruise_mps: float = 3.2               # calm repositioning speed cap (recovers short stamina)
    calm_accel_mps2: float = 0.8          # calm movement changes speed gently
    calm_decel_mps2: float = 1.5
    short_pace_high: float = 0.85         # urgent runs: power capped by the short reserve
    short_pace_low: float = 0.55
    short_pace_floor: float = 0.6
    budget_end_long: float = 0.05         # long-stamina match schedule: 1 at kick-off -> this at budget_match_s
    budget_match_s: float = 5400.0
    budget_band: float = 0.3
    budget_calm_floor: float = 0.7        # cruise x (floor + (1 - floor) x reserve)
    budget_urgent_floor: float = 0.65     # urgent power cap at zero reserve
    run_min_budget: float = 0.3           # schedule reserve needed to start a run
    # also cap the rule-controlled movement of the flow team (not carrier, chase or press) by the schedule
    pace_rule_moves: bool = False
    rule_budget_floor: float = 0.7
    # Tracking locomotion for the flow team's rule-controlled off-ball roles: keep the rule's move target,
    # follow its velocity (memory: previous target) and close the gap over track_tau_s, at most track_cruise_mps
    # with gentle speed changes unless the gap exceeds track_urgent_m or the target moves faster than
    # track_urgent_target_mps (then short-reserve and schedule caps only). () = off.
    track_roles: tuple[str, ...] = ()
    # Speed-change limits on the flow team's rule movement in rule_limit_roles (requested speed within
    # [now - decel dt, now + accel dt]). None = off.
    rule_accel_limit_mps2: float | None = 1.2
    rule_decel_limit_mps2: float = 2.0
    rule_limit_roles: tuple[str, ...] = ("marking", "goal_side_player", "box_runner_marking", "cover", "trailing")
    # Same limits for the rule's duel movement (chase, concede, jockey, press) and attack runs of the flow team;
    # None = that side unlimited, both None = off.
    duel_limit_roles: tuple[str, ...] = ("chase_due", "concede", "jockey", "contain", "retry_press", "goal_side_press")
    duel_accel_limit_mps2: float | None = None
    duel_decel_limit_mps2: float | None = None
    run_limit_roles: tuple[str, ...] = ("through_runner", "planned_receiver", "box_runner")
    run_accel_limit_mps2: float | None = None
    run_decel_limit_mps2: float | None = None
    # Requested speed within this band of the current speed keeps the current speed (all limited groups).
    limit_deadband_mps: float = 0.0
    # Protected dribble: a dribbling carrier (CONTROL) with an opponent within shield_pressure_m touches the ball
    # toward the candidate direction (12 around the goal direction, plus the rule's) that best trades progress
    # against safety: the touch point shield_lead_m ahead must stay closer to him than to any opponent (opponents
    # extrapolated shield_opp_lead_s); safety saturates at shield_safety_scale_m. Without it the rule touches
    # toward goal plus a fixed sideways nudge.
    shield_dribble: bool = False
    shield_pressure_m: float = 3.0
    shield_lead_m: float = 1.5
    shield_progress_weight: float = 0.5
    shield_safety_scale_m: float = 2.0
    shield_opp_lead_s: float = 0.3
    shield_speed_mps: float | None = None
    # Candidate touch directions at most this far from the goal direction (the rule's own direction is always a candidate).
    shield_max_angle_deg: float = 180.0
    # Only carriers behind this x (team frame, m) shield; ahead of it the rule's attacking dribble stays.
    shield_max_x: float = 52.5
    track_tau_s: float = 0.8
    track_cruise_mps: float = 4.0
    track_accel_mps2: float = 2.0
    track_decel_mps2: float = 3.0
    track_urgent_m: float = 8.0
    track_urgent_target_mps: float = 4.0
    track_jump_m: float = 3.0
    # A carrier with nobody within carrier_free_m runs at most carrier_cruise_mps. None = off.
    carrier_cruise_mps: float | None = None
    carrier_free_m: float = 6.0
    # Closing down a controlled carrier (opponent possesses, ball within press_close_m): the chase / press
    # roles approach at most press_approach_mps. None = off.
    press_approach_mps: float | None = None
    press_close_m: float = 10.0

    # --- defending block ---
    zonal_roles: bool = True              # replace the rule's shape/cover (and marking) movement
    zonal_replaces_marking: bool = False
    zonal_replaces_cover: bool = False
    block_line_behind_ball_m: float = 24.0
    # Per plan (BALANCE, GEGENPRESSING, POSSESSION, TIKI_TAKA) in place of block_line_behind_ball_m; a smaller
    # value holds a higher line. None = block_line_behind_ball_m for every plan.
    block_line_plan_behind_ball_m: tuple[float, float, float, float] | None = (20.0, 24.0, 24.0, 20.0)
    block_line_min_x: float = -42.0
    block_line_max_x: float = 0.0
    block_depth_m: float = 30.0
    block_width_scale: float = 0.62
    block_ball_y_follow: float = 0.35
    defend_arrive_s: float = 1.2

    # --- carrier control reach ---
    # The rule lets a carrier dribble (CONTROL) only with the ball within receive_distance_m (1.15 m); the
    # environment accepts the touch out to carry radius + ball radius (1.21 m). A sprinting dribbler whose ball
    # drifts past 1.15 m is left with PASS / SHOOT. True: the flow team's rule core uses the rule
    # option possessor_control_contact_extension_enabled (the carrier's low ball up to the contact reach); the
    # other team keeps the plain rule policy.
    carrier_contact_control: bool = False

    # --- on-ball tempo ---
    settle_ticks: int = 8                 # after a reception with no opponent within settle_space_m
    settle_space_m: float = 6.0
    settle_release_pressure_m: float = 4.0
    settle_touch_power: float = 0.06

    # --- on-ball choices (flow/onball.py) for the team-mate on the ball ---
    pass_to_runner: bool = True           # find the depth runner when his lane is open enough
    runner_completion: float = 0.6
    # Escape / risky-pass swaps (off by default).
    escape_pass: bool = False             # pressed and about to dribble: play a safe pass instead
    escape_pressure_m: float = 2.5
    replace_risky_pass: bool = False      # the rule's pass is likely intercepted and a safe one exists
    risky_completion: float = 0.55
    safe_completion: float = 0.85
    safe_receiver_space_m: float = 4.0
    pass_min_m: float = 5.0
    pass_max_m: float = 35.0
    pass_gain_weight: float = 1.0
    pass_space_weight: float = 0.3

    def __post_init__(self) -> None:
        if not isinstance(self.rule, RulePolicyConfig):
            raise TypeError("rule must be a RulePolicyConfig")
        for name in ("commit_ticks", "settle_ticks"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        for name in ("arrive_s", "defend_arrive_s", "opponent_speed_mps", "spacing_radius_m", "move_cost_m",
                     "lane_prior_m", "block_depth_m", "behind_base_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if self.block_line_plan_behind_ball_m is not None:
            values = self.block_line_plan_behind_ball_m
            if not isinstance(values, tuple) or len(values) != 4 or not all(0.0 < v < float("inf") for v in values):
                raise ValueError("block_line_plan_behind_ball_m must be None or a tuple of 4 finite positive values")
        if self.line_retreat_mps is not None and not self.line_retreat_mps > 0.0:
            raise ValueError("line_retreat_mps must be positive or None")
        if self.attack_cruise_mps is not None and not self.attack_cruise_mps > 0.0:
            raise ValueError("attack_cruise_mps must be positive or None")
        if not self.weight_behind_base >= 0.0:
            raise ValueError("weight_behind_base must be non-negative")
        if not 0.0 < self.jog_power <= 1.0:
            raise ValueError("jog_power must be in (0, 1]")
        for name in ("run_ticks", "run_cooldown_ticks"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if not 0.0 < self.spot_smoothing <= 1.0:
            raise ValueError("spot_smoothing must be in (0, 1]")
        from messi.policies.flow.engine.rule_based import MOVE_ROLE_NAMES
        if not isinstance(self.track_roles, tuple) or any(r not in MOVE_ROLE_NAMES for r in self.track_roles):
            raise ValueError("track_roles must be a tuple of rule move role names")
        for name in ("rule_limit_roles", "duel_limit_roles", "run_limit_roles"):
            roles = getattr(self, name)
            if not isinstance(roles, tuple) or any(r not in MOVE_ROLE_NAMES for r in roles):
                raise ValueError(f"{name} must be a tuple of rule move role names")
        for name in ("rule_accel_limit_mps2", "rule_decel_limit_mps2", "duel_accel_limit_mps2",
                     "duel_decel_limit_mps2", "run_accel_limit_mps2", "run_decel_limit_mps2"):
            value = getattr(self, name)
            if value is not None and not value > 0.0:
                raise ValueError(f"{name} must be positive or None")
        for name in ("shield_pressure_m", "shield_lead_m", "shield_safety_scale_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if not (self.shield_progress_weight >= 0.0 and self.shield_opp_lead_s >= 0.0):
            raise ValueError("shield_progress_weight and shield_opp_lead_s must be non-negative")
        if not 0.0 <= self.shield_max_angle_deg <= 180.0:
            raise ValueError("shield_max_angle_deg must be in [0, 180]")
        if self.shield_speed_mps is not None and not self.shield_speed_mps > 0.0:
            raise ValueError("shield_speed_mps must be positive or None")
        if not self.limit_deadband_mps >= 0.0:
            raise ValueError("limit_deadband_mps must be non-negative")
        for name in ("track_tau_s", "track_cruise_mps", "track_accel_mps2", "track_decel_mps2", "track_jump_m"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        for name in ("cruise_mps", "calm_accel_mps2", "calm_decel_mps2", "budget_match_s", "budget_band"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= self.short_pace_low < self.short_pace_high <= 1.0:
            raise ValueError("need 0 <= short_pace_low < short_pace_high <= 1")
        for name in ("short_pace_floor", "budget_end_long", "budget_calm_floor", "budget_urgent_floor",
                     "run_min_short", "run_min_budget", "rule_budget_floor", "runner_completion",
                     "risky_completion", "safe_completion"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


DEFAULT_FLOW_POLICY_CONFIG = FlowPolicyConfig()
