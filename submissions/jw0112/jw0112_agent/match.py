"""Slot bookkeeping for the learned team (a trimmed copy of the training code's MatchSpec).

Slots 0..10 belong to team 0 and 11..21 to team 1; the first slot of a team is
its goalkeeper.  The learned policy drives the ten outfield slots of its team.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatchSpec:
    learner_team: int = 0
    team_size: int = 11
    # Denominator of the "episode progress" feature (control ticks): 6000 for
    # policies trained on 10-minute matches, 54000 for 90-minute training.
    episode_steps: int = 6000

    @property
    def learner_slots(self) -> tuple[int, ...]:
        base = self.learner_team * self.team_size
        return tuple(base + i for i in range(1, self.team_size))

    @property
    def learner_slot(self) -> int:
        return self.learner_slots[0]

    @property
    def num_learners(self) -> int:
        return len(self.learner_slots)


def team_slot_range(spec: MatchSpec, team: int) -> np.ndarray:
    return np.arange(team * spec.team_size, (team + 1) * spec.team_size, dtype=np.int32)


def team_slots(spec: MatchSpec, slot: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(own teammates excluding ``slot`` -- goalkeeper first --, opponents)."""

    slot = spec.learner_slot if slot is None else slot
    own = [s for s in team_slot_range(spec, spec.learner_team) if s != slot]
    return np.asarray(own, dtype=np.int32), team_slot_range(spec, 1 - spec.learner_team)


def learner_index_tables(spec: MatchSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slots = np.asarray(spec.learner_slots, dtype=np.int32)
    own = np.stack([team_slots(spec, int(s))[0] for s in slots])
    return slots, own, team_slot_range(spec, 1 - spec.learner_team)
