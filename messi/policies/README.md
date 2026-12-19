# Policies

The built-in policy is **flow** (`messi.policies.flow`, exported as `messi.flow_policy` and `messi.DEFAULT_POLICY`). It is a stateful rule policy that controls all players of both teams.

## Flow policy

`flow_policy(state, roster, tactical_plan, key, *, flow_team=None, config=DEFAULT_FLOW_POLICY_CONFIG)` returns `(IntentAction, PolicyMemory)`. Store the memory back with `state._replace(policy_memory=memory)` before the transition; `reset_environment` starts it empty and the halftime reset clears it.

- **Base decisions** come from the policy's rule engine (`messi.policies.flow.engine`): observation (`observe_policy`), on-ball choices, restarts, goalkeeper, chase and press.
- **Flow layer** (`flow/policy.py`) replaces in open play the attacking team's free off-ball movement (space-seeking spots held in memory, a depth holder and timed runs), the defending team's shape and cover movement (a compact zonal block), the carrier's release after an unpressed reception (a short settle), and some on-ball choices (`flow/onball.py`: escape pressure, avoid risky passes, find the runner). A stamina budget paces the movement.
- **Tactical plans**: `tactical_plan` is an `int32[2]` array with one `RuleTacticalPlan` per team, built with `make_rule_tactical_plan(team_0, team_1)`. The plans are `BALANCE` (default), `GEGENPRESSING`, `POSSESSION` and `TIKI_TAKA`; `RULE_TACTICAL_PLAN_SPECS` describes each.
- **Defending line**: the zonal block holds its line 24 m behind the ball, 20 m for `BALANCE` and `TIKI_TAKA` (`FlowPolicyConfig.block_line_plan_behind_ball_m`).
- `flow_team`: `None` (the default) plays flow for both teams. A team index plays flow for that team and the engine's plain rule decisions for the other.
- The rule engine predicts its own contacts with the tighter `envelope="legacy"` intent mask (see the [environment guide](../environment/README.md)).

### Memory horizon

Memory slots and their meaning are listed at the top of `flow/policy.py`. With the default configuration (one control step = 0.1 s) the policy reads at most:

| memory | past steps |
|---|---|
| depth-run start and cooldown (team) | 55 (run 25 + cooldown 30) |
| committed attacking spot | 27 (20 + 0-7 per player) |
| settle after a reception | 8 |
| previous possessor flag, previous rule target | 1 |
| smoothed movement spot (exponential, α 0.1) | no hard limit while the player keeps moving by flow; values older than 44 steps carry under 1 % of the weight in total (0.9^44); reset when the player leaves flow movement |

Team counters `team_int[3:7]` accumulate over a half for diagnostics only. All memory is cleared at halftime.

## Recording

`messi.analysis.make_policy_recording_chunk` and `make_policy_summary_chunk` build match kernels with flow for both teams. The policy context is the plan pair; the memory is carried in the state.
