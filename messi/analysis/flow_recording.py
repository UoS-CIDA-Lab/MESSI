"""Connect the default (flow) policy to bounded match recording and summaries.

Both teams play the flow policy; the context is the tactical plan pair ``[2]`` (``RuleTacticalPlan`` values of
the flow engine). The policy memory lives in ``State.policy_memory`` (reset_environment starts it empty).
"""

from __future__ import annotations

from messi.analysis.recording import make_match_recording_chunk
from messi.analysis.summary import make_match_summary_chunk
from messi.environment.episode import DEFAULT_MATCH_CONFIG, MatchConfig
from messi.policies.flow import DEFAULT_FLOW_POLICY_CONFIG, FlowPolicyConfig, flow_policy
from messi.policies.flow.engine.rule_based import DEFAULT_RULE_TACTICAL_PLAN


def _policy(config: FlowPolicyConfig):
    def policy(state, roster, tactical_plan, key):
        return flow_policy(state, roster, tactical_plan, key, config=config)

    return policy


def make_policy_recording_chunk(
    max_steps: int,
    *,
    config: FlowPolicyConfig = DEFAULT_FLOW_POLICY_CONFIG,
    match_config: MatchConfig = DEFAULT_MATCH_CONFIG,
    state_profile: str = "auto",
    **transition_kwargs,
):
    """Bounded match recorder with the default flow policy for both teams."""

    return make_match_recording_chunk(
        max_steps, _policy(config), match_config=match_config, policy_takes_key=True,
        policy_takes_context=True, policy_context=DEFAULT_RULE_TACTICAL_PLAN, policy_updates_memory=True,
        state_profile=state_profile, **transition_kwargs,
    )


def make_policy_summary_chunk(
    max_steps: int,
    *,
    config: FlowPolicyConfig = DEFAULT_FLOW_POLICY_CONFIG,
    match_config: MatchConfig = DEFAULT_MATCH_CONFIG,
    **transition_kwargs,
):
    """Score-and-possession summary kernel with the default flow policy for both teams."""

    return make_match_summary_chunk(
        max_steps, _policy(config), match_config=match_config, policy_takes_key=True,
        policy_takes_context=True, policy_context=DEFAULT_RULE_TACTICAL_PLAN, policy_updates_memory=True,
        **transition_kwargs,
    )


__all__ = ["make_policy_recording_chunk", "make_policy_summary_chunk"]
