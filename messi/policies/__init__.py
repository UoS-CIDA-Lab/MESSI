"""Built-in MESSI policies.

The default policy is flow (`messi.policies.flow`), a stateful rule policy. On top of the base decisions of its own
engine (`messi.policies.flow.engine`) it adds off-ball space creation, a zonal block and on-ball adjustments, and keeps
player and team memory in `State.policy_memory`. The tactical plan (`RuleTacticalPlan`) belongs to the flow engine.
"""

from messi.environment.observation import PolicyObservation
from messi.policies.flow import DEFAULT_FLOW_POLICY_CONFIG, FlowPolicyConfig, flow_policy
from messi.policies.flow.engine.rule_based import (
    DEFAULT_RULE_TACTICAL_PLAN,
    DEFAULT_RULE_TACTICAL_POOL,
    RULE_TACTICAL_PLAN_SCHEMA,
    RULE_TACTICAL_PLAN_SPECS,
    RuleTacticalPlan,
    RuleTacticalPlanSpec,
    make_rule_tactical_plan,
    migrate_rule_tactical_plan,
    observe_policy,
)

DEFAULT_POLICY = flow_policy
DEFAULT_POLICY_CONFIG = DEFAULT_FLOW_POLICY_CONFIG

__all__ = [
    "DEFAULT_FLOW_POLICY_CONFIG",
    "DEFAULT_POLICY",
    "DEFAULT_POLICY_CONFIG",
    "DEFAULT_RULE_TACTICAL_PLAN",
    "DEFAULT_RULE_TACTICAL_POOL",
    "FlowPolicyConfig",
    "PolicyObservation",
    "RULE_TACTICAL_PLAN_SCHEMA",
    "RULE_TACTICAL_PLAN_SPECS",
    "RuleTacticalPlan",
    "RuleTacticalPlanSpec",
    "flow_policy",
    "make_rule_tactical_plan",
    "migrate_rule_tactical_plan",
    "observe_policy",
]
