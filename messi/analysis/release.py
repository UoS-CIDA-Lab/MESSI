"""Host classification of actual intentional releases, separate from the physical kick flag."""

from dataclasses import dataclass

import numpy as np

from messi.core.action import INTENT_PASS, INTENT_SHOOT
from messi.core.contact import MECHANISM_HEAD, OUTCOME_RELEASE


@dataclass(frozen=True, slots=True)
class AppliedReleaseClassification:
    release: np.ndarray
    head_candidate: np.ndarray
    head_release: np.ndarray
    head_power_known: np.ndarray
    head_zero_power: np.ndarray
    actor_power: np.ndarray


def classify_applied_releases(event, actions=None):
    """Join [frame] receipts and [frame,player] actions exactly on the actor.

    The recorded IntentAction force_to_ball[...,2] is interpreted like the public decode:
    nonfinite→0, [-1,1] clip and L∞ radial power. A decoded force_power is also accepted.
    Without actions, HEAD positive/noop is unobserved and is not guessed as a release.
    The physical foot meaning of kick_applied is unchanged.
    """
    occurred = np.asarray(event.occurred, dtype=bool)
    intent = np.asarray(event.intent)
    kick = np.asarray(event.kick_applied, dtype=bool)
    if occurred.ndim != 1 or intent.shape != occurred.shape or kick.shape != occurred.shape:
        raise ValueError('release receipts must share the same [frame] shape')
    mechanism = np.asarray(getattr(event, 'mechanism', np.zeros_like(intent)))
    outcome = np.asarray(getattr(event, 'outcome', np.zeros_like(intent)))
    actor = np.asarray(event.actor)
    if any(v.shape != occurred.shape for v in (mechanism, outcome, actor)):
        raise ValueError('release actor/mechanism/outcome shape mismatch')
    if actor.dtype.kind not in 'iu':
        raise ValueError('release actor must be an integer slot index')
    requested = np.isin(intent, (INTENT_PASS, INTENT_SHOOT))
    candidate = occurred & requested & (mechanism == MECHANISM_HEAD) & (outcome == OUTCOME_RELEASE)
    power = np.full(occurred.shape, np.nan, dtype=np.float64)
    if actions is not None:
        values = getattr(actions, 'force_power', None)
        if values is not None:
            values = np.asarray(values)
            if values.ndim != 2 or values.shape[0] != len(occurred):
                raise ValueError('decoded force_power must be [frame,player]')
        elif hasattr(actions, 'force_to_ball'):
            raw = np.asarray(actions.force_to_ball)
            if raw.ndim != 3 or raw.shape[0] != len(occurred) or raw.shape[-1] != 2:
                raise ValueError('IntentAction.force_to_ball must be [frame,player,2]')
            sanitized = np.clip(np.nan_to_num(raw, nan=0., posinf=0., neginf=0.), -1., 1.)
            values = np.max(np.abs(sanitized), axis=-1)
        if values is not None:
            valid_actor = (actor >= 0) & (actor < values.shape[1])
            frames = np.flatnonzero(valid_actor)
            power[frames] = values[frames, actor[frames].astype(int)]
    known = candidate & np.isfinite(power)
    head = known & (power > 0.)
    return AppliedReleaseClassification(
        release=occurred & requested & (kick | head), head_candidate=candidate,
        head_release=head, head_power_known=known, head_zero_power=known & (power <= 0.),
        actor_power=power,
    )
