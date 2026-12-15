"""Host-only spatial and outcome diagnostics of already recorded SHOOTs. Not a policy-quality estimate."""

from __future__ import annotations

import math

import numpy as np

from messi.analysis.causal import (
    GOAL_MOUTH_HALF_WIDTH_M,
    SHOT_OUTCOMES,
    is_goal_directed_shot,
    is_shot_attempt,
)

SHOT_CONTEXT_SCHEMA = "messi.shot-context/1"


def summarize_shot_context(rows, *, goal_line_x=52.5, live_ball_minutes=None):
    """Summarize raw near/GD separately from one team's causal SHOOT rows.

    Coordinates are attack-normalized metres; angle is the horizontal angle in degrees subtended
    by the two goalposts at the source. Distance/angle bins are left-closed, right-open, and the
    last bin is unbounded. When a goalpost coincides with the source only the angle is unknown.
    live_ball_minutes is the team's total live exposure in the match (not possession time).
    None/0 exposure gives rate=None. Unobserved source/direction is not excluded from the near
    population but reported separately as classification_unknown.
    """
    goal_line_x = float(goal_line_x)
    if not math.isfinite(goal_line_x) or goal_line_x <= 0:
        raise ValueError("goal_line_x must be finite and positive")
    if live_ball_minutes is not None:
        live_ball_minutes = float(live_ball_minutes)
        if not math.isfinite(live_ball_minutes) or live_ball_minutes < 0:
            raise ValueError("live_ball_minutes must be a finite non-negative value")
    rows = tuple(rows)
    classified = []
    unknown = 0
    for row in rows:
        source = row.get("attack_normalized_source_position")
        direction = row.get("attack_normalized_direction")
        if source is None or direction is None:
            unknown += 1
            continue
        source, direction = np.asarray(source), np.asarray(direction)
        if source.ndim != 1 or direction.ndim != 1 or source.size < 2 or direction.size < 2:
            raise ValueError("source/direction must be vectors with at least 2 components")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(direction)):
            unknown += 1
            continue
        if is_shot_attempt(row, goal_line_x=goal_line_x):
            classified.append(row)

    def summarize(selected):
        count = len(selected)
        outcomes = {name: sum(row.get("outcome") == name for row in selected)
                    for name in SHOT_OUTCOMES}
        outcome_known = sum(outcomes.values())
        goals = outcomes["goal"]
        return {
            "count": count,
            "outcomes": outcomes,
            "outcome_known_count": outcome_known,
            "outcome_unknown_count": count - outcome_known,
            "outcome_coverage": outcome_known / count if count else None,
            "causal_goal_conversion": goals / count if count else None,
            "releases_per_team_live_minute": count / live_ball_minutes
            if live_ball_minutes else None,
            "causal_goals_per_team_live_minute": goals / live_ball_minutes
            if live_ball_minutes else None,
        }

    def population(selected):
        distances = []
        angles = []
        boxes = []
        for row in selected:
            x, y = (float(v) for v in row["attack_normalized_source_position"][:2])
            dx = goal_line_x - x
            distances.append(math.hypot(dx, y))
            left_y, right_y = -GOAL_MOUTH_HALF_WIDTH_M - y, GOAL_MOUTH_HALF_WIDTH_M - y
            if math.hypot(dx, left_y) == 0 or math.hypot(dx, right_y) == 0:
                angles.append(None)
            else:
                angles.append(math.degrees(math.atan2(
                    abs(dx * (right_y - left_y)), dx * dx + left_y * right_y)))
            boxes.append(x >= goal_line_x - 16.5 and abs(y) <= 20.16)

        def bins(values, edges):
            result = []
            for low, high in zip(edges[:-1], edges[1:], strict=True):
                result.append({
                    "lower_inclusive": low, "upper_exclusive": high,
                    **summarize([row for row, value in zip(selected, values, strict=True)
                                 if value is not None and low <= value
                                 and (high is None or value < high)]),
                })
            return result

        return {
            **summarize(selected),
            "distance_known_count": len(distances),
            "distance_unknown_count": 0,
            "distance_coverage": 1.0 if selected else None,
            "mean_distance_m": sum(distances) / len(distances) if distances else None,
            "angle_known_count": sum(value is not None for value in angles),
            "angle_unknown_count": sum(value is None for value in angles),
            "angle_coverage": sum(value is not None for value in angles) / len(angles)
            if angles else None,
            "distance_bins_m": bins(distances, (0, 10, 20, 30, None)),
            "goal_opening_angle_bins_deg": bins(angles, (0, 15, 30, 45, None)),
            "box": {name: summarize([row for row, inside in zip(selected, boxes, strict=True)
                                     if inside == expected])
                    for name, expected in (("inside", True), ("outside", False))},
        }

    directed = [row for row in classified if is_goal_directed_shot(row, goal_line_x=goal_line_x)]
    return {
        "schema": SHOT_CONTEXT_SCHEMA,
        "basis": "causal_near_goal_forward_release_not_provider_shots_or_xg",
        "angle_basis": "horizontal_goalpost_opening_angle_degrees",
        "live_ball_minutes": live_ball_minutes,
        "submitted_shoot_count": len(rows),
        "classification_unknown_count": unknown,
        "classification_coverage": (len(rows) - unknown) / len(rows) if rows else None,
        "classified_other_shoot_count": len(rows) - unknown - len(classified),
        "policy_shot_quality": "not_observed",
        "raw_near_goal": population(classified),
        "goal_directed": population(directed),
    }
