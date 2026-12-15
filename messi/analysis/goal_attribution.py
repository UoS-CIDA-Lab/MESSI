"""Separate the authoritative last contact and the release origin at the goal boundary."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from messi.core.action import (
    INTENT_CHALLENGE,
    INTENT_CONTROL,
    INTENT_PASS,
    INTENT_SHOOT,
)
from messi.core.constants import BALL_EVENT_GOAL


def extract_goal_last_contacts(states, receipts, team_id, *, frame_offset=0):
    """Return the last contact per goal from host post-step state/receipts.

    Uses boundary.scoring_team and the roster team instead of the left/right direction. For
    several contacts in one frame the environment-preserved possession.last_contact is used as is.
    Player identity generation credit and the provider's shot intent are not estimated.
    """
    team = np.asarray(team_id)
    boundary = receipts.boundary
    goals = np.flatnonzero(np.asarray(boundary.occurred, dtype=bool)
                           & (np.asarray(boundary.kind) == BALL_EVENT_GOAL))
    contact = states.possession.last_contact
    rows = []
    for frame in goals:
        scoring_team = int(boundary.scoring_team[frame])
        if scoring_team not in (0, 1):
            raise ValueError("goal boundary scoring_team must be 0 or 1")
        actor = int(contact.actor[frame])
        mechanism = int(contact.mechanism[frame])
        known = 0 <= actor < len(team) and int(team[actor]) in (0, 1) and mechanism != 0
        rows.append({
            "frame": int(frame_offset + frame), "scoring_team": scoring_team,
            "actor": actor, "contact_team": int(team[actor]) if known else -1,
            "contact_known": known, "intent": int(contact.intent[frame]),
            "mechanism": mechanism, "outcome": int(contact.outcome[frame]),
            "kick_applied": bool(contact.kick_applied[frame]),
            "intent_source": int(contact.intent_source[frame]),
            "own_goal_last_touch": int(team[actor]) != scoring_team if known else None,
            "basis": "post_step_authoritative_last_contact_at_goal_boundary",
        })
    return tuple(rows)


def summarize_goal_last_contacts(rows, scores):
    """Return contact intent and unmeasured goals using a single-match scoreboard as denominator.

    Requires non-negative integer scores for both teams, scoring_team in 0/1 and unique goal frames.
    Invalid input is rejected with ValueError; a negative index is never read as the opponent team.
    """
    scores = tuple(scores)
    if len(scores) != 2 or any(isinstance(score, bool) or not isinstance(score, Integral) or score < 0 for score in scores):
        raise ValueError("scoreboard must be non-negative integers for both teams")
    categories = {INTENT_CONTROL: "control_goals", INTENT_PASS: "pass_goals",
                  INTENT_SHOOT: "shoot_goals", INTENT_CHALLENGE: "challenge_goals"}
    result = [{"scoreboard_goals": int(score), "observed_goal_events": 0,
               "control_goals": 0, "pass_goals": 0, "shoot_goals": 0,
               "challenge_goals": 0, "other_goals": 0, "unknown_contact_goals": 0,
               "own_goal_last_touch": 0, "missing_goal_events": 0} for score in scores]
    frames = set()
    for row in rows:
        scoring_team = row["scoring_team"]
        if isinstance(scoring_team, bool) or not isinstance(scoring_team, Integral) or scoring_team not in (0, 1):
            raise ValueError("goal row scoring_team must be the integer 0 or 1")
        if "frame" in row:
            frame = row["frame"]
            if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0 or frame in frames:
                raise ValueError("goal row frames must be unique non-negative integers")
            frames.add(frame)
        target = result[int(scoring_team)]
        target["observed_goal_events"] += 1
        category = categories.get(int(row["intent"]), "other_goals") if row["contact_known"] else "unknown_contact_goals"
        target[category] += 1
        target["own_goal_last_touch"] += int(row["own_goal_last_touch"] is True)
    for target in result:
        missing = target["scoreboard_goals"] - target["observed_goal_events"]
        if missing < 0:
            raise ValueError("more observed goal boundaries than the scoreboard")
        target["missing_goal_events"] = missing
    return tuple(result)


def normalize_goal_contact_summary(value, score):
    empty = summarize_goal_last_contacts((), (score, 0))[0]
    if value is None:
        return empty
    if set(value) != set(empty) or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in value.values()):
        raise ValueError("last-contact goal summary must have the defined non-negative integer fields")
    result = {k: int(v) for k, v in value.items()}
    categories = ('control_goals', 'pass_goals', 'shoot_goals', 'challenge_goals', 'other_goals', 'unknown_contact_goals')
    if (result['scoreboard_goals'] != score
            or sum(result[k] for k in categories) != result['observed_goal_events']
            or result['observed_goal_events'] + result['missing_goal_events'] != score
            or result['own_goal_last_touch'] > result['observed_goal_events'] - result['unknown_contact_goals']):
        raise ValueError("last-contact goal summary numerator and denominator do not match")
    return result


def merge_goal_contact_summaries(values):
    result = summarize_goal_last_contacts((), (0, 0))[0]
    for value, score in values:
        for key, count in normalize_goal_contact_summary(value, score).items():
            result[key] += count
    return result
