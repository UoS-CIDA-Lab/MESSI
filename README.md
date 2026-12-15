<div align="center">

<img src="assets/messi-wordmark.svg" alt="MESSI: a multi-agent Match Environment for Soccer Simulation and Intelligence" width="640">

<h1>MESSI</h1>

<strong>A JAX-based football match environment</strong>

<p>
  <a href="assets/intro-10s.mp4">
    <img src="assets/intro-10s.gif" alt="Ten seconds of a MESSI football match simulation" width="800">
  </a>
</p>

<sub>A 10-second excerpt (00:13–00:23) from the introduction video. Select the GIF to watch the MP4 clip.</sub>

</div>

---

MESSI is a JAX-based 11-a-side football match simulation environment with a built-in rule-based policy. It supports batches of independent matches and represents match transitions and policy inputs as fixed-shape data suitable for JAX transformations (`jit`, `vmap`, `pmap`).

## Getting started

Python 3.11 or later is required.

```bash
python -m pip install -e .
```

For GPU support, follow the [official JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for your device and CUDA version. On a shared server, select a specific GPU before starting Python, for example with `CUDA_VISIBLE_DEVICES=0`. For CPU execution, set `JAX_PLATFORMS=cpu`.

Set the reproducibility options before starting Python. MESSI requires the legacy Threefry stream, and GPU validation requires exactly one XLA autotuning level 0 flag. Do not use level 4 for seeded comparisons.

```bash
export JAX_THREEFRY_PARTITIONABLE=0
export XLA_FLAGS="--xla_gpu_autotune_level=0"
```

Repeat seeded comparisons with the same JAX version, device type, device count, batch shape, and configuration. A seed does not guarantee identical results across different hardware, software versions, or scalar and batched execution paths.

This example creates a match and advances one control frame with the built-in policy.

```python
import jax
import messi

reset_key, policy_key, frame_key = jax.random.split(jax.random.key(0), 3)
episode = messi.reset_environment(reset_key)
plans = messi.make_rule_tactical_plan("POSSESSION", "BALANCE")  # one tactical plan per team

action, memory = messi.flow_policy(episode.state, episode.roster, plans, policy_key)
state = episode.state._replace(policy_memory=memory)  # the built-in policy is stateful
result = messi.transition_match(state, episode.roster, action, frame_key, episode.setup)
print(result.state.score, result.reward, result.done)
```

- `result.state` is the next match state.
- `result.reward` holds the score-based reward of both teams: +1 / −1 for a goal.
- `result.done` reports termination or the time limit.

An external policy can read `messi.observe_policy(state, roster)` (a `PolicyObservation`), produce an `IntentAction` for every player, and pass it to `transition_match` or a rollout API. To control one team yourself, take the other team's rows from the built-in policy's action. Use separate random keys for reset, stochastic policy decisions, and match transitions.

## Built-in policy

`messi.flow_policy` controls all 22 players with rules. It keeps a small memory in `State.policy_memory` between control frames, covering off-ball runs, the defensive block, and settling after a reception. Each team plays one of four tactical plans: `BALANCE`, `GEGENPRESSING`, `POSSESSION` and `TIKI_TAKA`. It can serve as an opponent, a teacher for imitation learning, or a baseline. See the [policies guide](messi/policies/README.md).

## Project structure

- [`messi/core/README.md`](messi/core/README.md): action and state contracts, physics, and match rules
- [`messi/environment/README.md`](messi/environment/README.md): reset, observations, match clock, and management APIs
- [`messi/policies/README.md`](messi/policies/README.md): the built-in policy, its memory, and tactical plans
- [`messi/analysis/README.md`](messi/analysis/README.md): bounded match recording and detailed reports
- [`messi/rendering/README.md`](messi/rendering/README.md): JSON, Markdown, HTML, and optional MP4 exports

## Scope and limitations

- The default match lasts 90 minutes across two halves, with up to 5 minutes of added time per half (10 minutes per match). Match timing and physics resolution are configurable.
- The match rules cover the main Laws of the Game (offside, fouls and cards, restarts, goalkeeper handling, half-time and added time). They are not a complete implementation of the official rules, and there is no advantage rule.
- The built-in policy is a hand-written rule policy. It does not reproduce any particular team or league.
- By default, restarts wait only a 3-second countdown, so a match has more live-ball time than a real one. Compare event rates per live-ball minute (see the [environment guide](messi/environment/README.md)).
- Consult the public APIs and module guides for action, observation, and state contracts. Features without an implementation or verification should not be assumed to work.

## Attribution

MESSI was originally developed and maintained by **Hyunwoo Park** at CIDA Lab,
University of Seoul.

## License

MESSI is released under the [Apache License 2.0](LICENSE).

## Citation

If you use MESSI in research, cite the software and identify the Git commit used.
This BibTeX entry describes the repository; it does not represent a published paper.

```bibtex
@software{park_messi_2026,
  author    = {Park, Hyunwoo},
  title     = {{MESSI}: A Multi-agent Match Environment for Soccer Simulation and Intelligence},
  year      = {2026},
  publisher = {CIDA Lab, University of Seoul},
  url       = {https://github.com/UoS-CIDA-Lab/MESSI},
  note      = {Software; cite the exact Git commit used}
}
```
