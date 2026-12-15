# Match recording and analysis

`messi.analysis` turns a match-aware rollout into an event stream and a structured `MatchReport`. Recording is an explicit evaluation path; ordinary `advance_control` and `evaluate_control` still return only the final state.

## Bounded recording

`make_match_recording_chunk(max_steps, policy, ...)` creates a fixed-size JAX capture kernel. The policy reads the current state and roster and returns an action. `record_match` compiles and runs the kernel in chunks, transfers each bounded chunk to the host, accumulates statistics, and returns a `MatchRecording`. Its `maximum_steps` argument is a caller-specified cap; reaching it does not mean that the match ended naturally.

`make_policy_recording_chunk` is the built-in policy adapter. It plays `flow_policy` for both teams and carries the policy memory in the state. Pass a tactical plan pair through `record_match(..., policy_context=plans)`; the default is `DEFAULT_RULE_TACTICAL_PLAN` (both teams `BALANCE`). For a custom policy, use `make_match_recording_chunk`.

The report includes scores, possession, actions, event counts, passing and shooting outcomes, player movement, team shape, spatial occupancy, causal goal attribution, and `roster_summary`. The schema is `messi.match-report/29`. `roster_summary` captures each team's starting formation and the realized speed, height, reach, ball-control, and endurance attributes for each player generation. Starting formation describes the reset lineup, not the team's shape throughout the match. Some statistics require events and trajectory samples, so this path costs more than final-state training. `record_match_batch` provides the same aggregation for independent matches, using `vmap` on one local device and `pmap` across multiple local devices.

The default `state_profile="auto"` transfers only the post-step fields used by the structured report, plus a finite-value audit flag, when recording without a custom sink. A custom chunk or host sink automatically selects full post-step states so video and trajectory consumers retain their data. A kernel called directly still returns full states. Use `state_profile="full"` to force full recording or `state_profile="report"` to force compact report recording; the latter does not accept custom sinks. Both profiles produce the same report.

With `host_workers > 0`, `record_match_batch` defaults to `host_transport="auto"`:

- On Linux, report-only recording sends frame arrays through an anonymous shared-memory file when a worker group is between 8 MiB and 256 MiB.
- Smaller or larger groups, full-state recording, POSIX systems without `memfd`, and custom host worker sinks use a pipe.
- `host_transport="pipe"` forces the pipe. `"shared"` requests shared memory for every eligible group; it requires Linux and cannot be used with a custom host worker sink.
- The 256 MiB limit bounds each group's additional shared memory, and only one chunk batch is in flight.

The transport does not change the report.

`possession_share` counts only frames with a player directly controlling the ball. `live_chain_possession_share` also attributes live pass flight to the team of the last reliable contact, resetting when the ball is dead. Both shares use the two teams' attributed frames as their denominator. The live-chain measure approximates an event-chain possession view; it is not identical to any data provider's event definition.

## Score and possession summaries

For large evaluations that need no event stream or player heatmaps, use `make_policy_summary_chunk(chunk_size)` with `summarize_match_batch(kernel, states, rosters, keys, setups, maximum_steps, policy_contexts=plans)`. The generic `make_match_summary_chunk` accepts a custom policy. This path returns final scores, executed frames, controlled and live-chain possession counts, and termination status for each match. It keeps no per-frame trajectory. Possession is counted from each post-transition state, matching the detailed report, and the live-chain owner carries across chunk boundaries. `maximum_steps` remains a cap; inspect termination reasons before treating results as full matches. One local device uses `vmap`; multiple local devices use `pmap` over per-device `vmap`.

For seeded comparisons across different GPU counts on the same GPU model, pass `local_batch_size=N` to keep exactly `N` matches per GPU in each wave. The final wave pads with copies of its last match and discards those results. Record the GPU model, device count, local batch size, XLA settings, JAX version, and source revision with the results; exact equivalence across different GPU models has not been established. Leave the option unset for ordinary throughput runs.

## Outputs

`write_match_report(report, directory, title=...)` writes `match-report.json` and `match-report.md`. The JSON contains the full structured report; the English Markdown file highlights key fields and links conceptually to the same report object. For an HTML view and optional video, use [the rendering guide](../rendering/README.md).

The real-match values in `reference_context` are descriptive reference data. Their source measure differs from MESSI's next-distinct-contact measure, so the comparison does not establish statistical equivalence.

Recording does not automatically resolve manager requests such as substitutions. If your match requires a management decision, use the management API at that boundary.
