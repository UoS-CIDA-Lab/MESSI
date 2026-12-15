# Environment: match lifecycle and policy inputs

`messi.environment` provides match reset, observations, match timing, and management boundaries. See the [core guide](../core/README.md) for physics and rule transitions and the [policies guide](../policies/README.md) for the built-in policy.

## Starting a match

`reset_environment(key, ...)` returns a `ResetResult` containing the realised roster, bench, manager state, initial dynamic state, half-time setup, and selection results for one match. By default, it creates a roster with the standard number of players per team. You can also supply `TeamRoster` and eligible candidates.

The principal `ResetResult` fields are `state`, `roster`, `bench`, `manager`, and `setup`. Pass `state` to subsequent transitions, `roster` for player identity and abilities, and `setup` to `transition_match` for half-time handling.

Reset takes an explicit PRNG key. Record the key and input configuration for reproducibility. Changing the roster or reset options can change match conditions and the distribution of results.

## Observation

- `observe_all(state, roster)` builds a shared scene with player-relative positions and velocities, team-relative coordinates, ball information, stamina, and action readiness.
  - Stamina fields: long stamina; short stamina and its fast and slow stores; and `speed_limit_fraction`, the current speed cap divided by `max_speed` (stamina, and for a goalkeeper getting up after a dive, the ground cap).
  - The derived fields use the `long_stamina` and `short_stamina` passed to `observe_all`; `step_environment` passes its own.
  - A model can use only some of these fields.
- `observe_policy(state, roster)` adds player abilities and roles, current offside-position masks, the carried offside snapshot, direct-restart exemption, goalkeeper backpass restriction, yellow-card counts, the untouched opponent-corner release flag, sustained-pressure owner, defender and duration, and goalkeeper information to produce a `PolicyObservation`.
- The `intent_availability` functions compute a mask of available intents from the state.
  - The mask follows the same carrier rule as the contact geometry. `possessor` is the player recorded as having the ball. `controlling` is that player only while the ball is still within carry reach (`verified_controlled_carrier`).
  - Only a controlling opponent can be challenged. While nobody controls the ball, anyone near it may play it with `CONTROL`, `PASS` or `SHOOT`; this includes a dribbler's ball knocked ahead.
  - By default (`envelope="frame"`), the mask is an upper envelope of the contacts the physics can accept during the next control frame. It may open an intent that makes no contact, but it never closes one the physics accepts. It takes into account:
    - **Reach:** the closest approach of the ball's straight-line motion relative to the player within the frame, against his largest contact radius (outfield 1.4 m, goalkeeper 3.0 m hand reach), plus the ball radius, plus 0.125 m (0.5 × 25 m/s² × frame²).
    - **Deflections:** when that path passes within another player's own contact reach (at least 0.6 m for a body hit) or within 0.6 m of the goal frame, the ball may be played or deflected. The bound is then its travel in any direction, (ball speed + 21 m/s + the player's speed) × frame.
    - **What does not close it:**
      - possession at the frame start (the ball can be knocked loose, change hands or be released within the frame);
      - recovery locks that end within the frame (`intent_availability_from_state`);
      - the ball's height, which is not checked;
      - a restart taker's retouch (the physics applies it as an indirect free kick).

      Only a pending restart keeps the restart rule for its taker.
  - `envelope="legacy"` is a tighter mask: one 2.0 m radius at the frame start, gated by possession. It can close intents the physics would accept. The built-in policy uses it.
- `flatten_observation`, `unflatten_observation`, and the normalisation functions provide explicit control over the observation layout and normalisation settings.

`PolicyObservation` currently contains full information; it is not a partial-observation interface. If preprocessing observations for a neural network, retain the public layout and schema constants alongside the model.

Pressure duration is in seconds in `PolicyObservation` and divided by two in `NormalizedPolicyObservation`. 
For `P` players in one match, `SharedScene.relative_position` has shape `(P, P, 2)` for observer × target × xy. `position_team` has shape `(P, 2)` and orients the x-axis so that each player's team attacks toward +x. The default `observe_all` output uses unnormalised match units. Apply model-input normalisation explicitly with `make_observation_normalization` and `normalize_policy_observation`.

## Match progression and completion

`transition_match` performs one match-aware frame transition. `step_environment` returns the transition result together with a shared observation of the new state. `match_status` checks whether the current state is finished without taking another physics step.

The default `MatchConfig` sets half-time at 45 minutes, full-time at 90 minutes, up to 5 minutes of added time per period (10 minutes per match), a 15-minute half-time interval, and a minimum of seven players per team. A match can end if a team falls below the minimum or no restart taker is available. The relevant `MatchStatus` and `MatchTransition` fields report the reason.

`MatchTransition` returns `state`, two-team `reward`, `terminated`, `truncated`, `done`, `halftime_reset`, and `termination_reason`. For a one-frame score change `Δscore`, team 0 receives `Δscore[0]−Δscore[1]` and team 1 receives `Δscore[1]−Δscore[0]`: a goal is worth `+1/−1`. `terminated` indicates conditions such as too few players or a missing restart taker; `truncated` indicates the match time limit. `done` is true for either condition or if the caller passes `already_done=True`. An already-finished input freezes the state and yields zero reward.

Use the request/result API in `management.py` for restarts requiring manager input, substitutions, set-piece takers, and acting goalkeepers. A fixed rollout does not automatically supply all management decisions.

By default, a restart waits only for a 3-second countdown, which keeps dead-ball frames and rollout cost low. Event totals per match therefore cover more live play than a real match; compare event rates per minute of live ball rather than per-match totals.

For analysis, `REAL_DEAD_TIME_RESTART_PHYSICS` (opt-in, not the default) makes each restart wait for a realistic mean dead time after the stoppage:

| Restart | Wait |
|---|---|
| Throw-in | 14.8 s |
| Goal kick | 25.7 s |
| Corner | 30.4 s |
| Free kick, including offside | 30.9 s |
| Kick-off after a goal | 62.6 s |
| Penalty | 78.8 s |

Kick-offs that start a period are not delayed, and periods still end at the added-time cap.

## Long rollouts and retained outputs

`messi.control_rollout` accepts control-action trajectories and provides final-state, event-receipt, replay, and independent-match batch paths.

`advance_control` expects an action PyTree with a leading time axis `(T, …)` and returns only the final state. `advance_control_batch` expects a leading match axis `(B, …)` on state, roster, key, and action, with the time axis after the match axis on action. It uses `vmap` on one device and `pmap` on multiple local devices. If `B` is not divisible by the device count, it pads internally and removes the padding from the result.

- Choose the final-state path for ordinary training or the event-receipt path when events are needed.
- Retaining receipts or full trajectories consumes additional output memory.
- `advance_control_batch` selects the device mapping internally. Check its batch contract before wrapping it in another `pmap`.
- For a long match with management boundaries, handle each chunk and boundary response from `make_managed_advance`, then resume explicitly.

Performance depends on batch size, horizon, retained outputs, compilation state, and device count. No throughput or memory figure is guaranteed without measurement.

For an entire match with bounded device output and a detailed report, use [match recording](../analysis/README.md). Its report-only path reduces each captured chunk on the host; video export retains the dense host trajectory only when requested.
