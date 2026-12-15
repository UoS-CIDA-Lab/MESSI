"""Low-frequency match timeline aggregation that preserves chunk boundaries."""

from __future__ import annotations

import numpy as np

from messi.core.contact import (
    INTENT_SOURCE_NONE,
    OUTCOME_CATCH,
    OUTCOME_INTERCEPTION,
    OUTCOME_RELEASE,
    OUTCOME_TACKLE_WON,
    OUTCOME_TRAP,
)


_CHAIN_CONTACT_OUTCOMES = frozenset((
    OUTCOME_CATCH, OUTCOME_INTERCEPTION, OUTCOME_RELEASE,
    OUTCOME_TACKLE_WON, OUTCOME_TRAP,
))


def live_chain_teams(states, roster_team, previous_team: int = -1):
    """Attribute live pass flight to the latest reliable team contact."""
    live = np.asarray(states.ball.live, dtype=bool)
    direct = np.asarray(states.possession.team, dtype=np.int32)
    contact = states.possession.last_contact
    actor = np.asarray(contact.actor, dtype=np.int32)
    source = np.asarray(contact.intent_source, dtype=np.int32)
    outcome = np.asarray(contact.outcome, dtype=np.int32)
    roster_team = np.asarray(roster_team, dtype=np.int32)
    result = np.full(live.shape, -1, dtype=np.int32)
    chain_team = int(previous_team)
    for index in range(live.size):
        if not live[index]:
            chain_team = -1
        elif direct[index] in (0, 1):
            chain_team = int(direct[index])
        elif (
            0 <= actor[index] < roster_team.size
            and source[index] != INTENT_SOURCE_NONE
            and outcome[index] in _CHAIN_CONTACT_OUTCOMES
        ):
            chain_team = int(roster_team[actor[index]])
        result[index] = chain_team
    return result, chain_team


class PossessionTimelineAccumulator:
    def __init__(self, *, control_dt: float, interval_s: float = 30.0) -> None:
        self._dt = float(control_dt)
        interval_s = float(interval_s)
        if not np.isfinite(self._dt) or self._dt <= 0.0:
            raise ValueError("control_dt must be a finite positive number")
        if not np.isfinite(interval_s) or interval_s <= 0.0:
            raise ValueError("interval_s must be a finite positive number")
        self._interval_frames = max(1, round(interval_s / self._dt))
        self._frames = 0
        self._controlled = np.zeros(2, dtype=np.int64)
        self._live_chain = np.zeros(2, dtype=np.int64)
        self._has_live_chain = False
        self._points: list[dict[str, object]] = []

    def add(self, owner_team, live_chain_team=None) -> None:
        owner_team = np.asarray(owner_team, dtype=np.int32)
        if live_chain_team is not None:
            live_chain_team = np.asarray(live_chain_team, dtype=np.int32)
            if live_chain_team.shape != owner_team.shape:
                raise ValueError("live_chain_team must match owner_team shape")
            self._has_live_chain = True
        for index, team in enumerate(owner_team):
            if team in (0, 1):
                self._controlled[team] += 1
            if live_chain_team is not None and live_chain_team[index] in (0, 1):
                self._live_chain[live_chain_team[index]] += 1
            self._frames += 1
            if self._frames % self._interval_frames == 0:
                self._append()

    def _append(self) -> None:
        total = max(int(np.sum(self._controlled)), 1)
        point = {
                "frame": self._frames,
                "time_s": self._frames * self._dt,
                "controlled_frames": (
                    int(self._controlled[0]),
                    int(self._controlled[1]),
                ),
                "share": (
                    float(self._controlled[0]) / total,
                    float(self._controlled[1]) / total,
                ),
            }
        if self._has_live_chain:
            chain_total = max(int(np.sum(self._live_chain)), 1)
            point["live_chain_frames"] = (
                int(self._live_chain[0]), int(self._live_chain[1])
            )
            point["live_chain_share"] = (
                float(self._live_chain[0]) / chain_total,
                float(self._live_chain[1]) / chain_total,
            )
        self._points.append(point)

    def finish(self) -> tuple[dict[str, object], ...]:
        if self._frames and (
            not self._points or self._points[-1]["frame"] != self._frames
        ):
            self._append()
        return tuple(self._points)
