# Core: match state and control contracts

`messi.core` defines actions, the authoritative dynamic state, rosters, physics, and match rule transitions for a control frame. See [`messi/environment`](../environment/README.md) for training and evaluation interfaces and [`messi/policies`](../policies/README.md) for built-in decision-making.

## Action

`IntentAction` contains a categorical intent and normalised continuous controls for each player.

- The five intents are `MOVE`, `CONTROL`, `PASS`, `SHOOT`, and `CHALLENGE`.
- Continuous controls comprise two movement axes, two ball-force direction axes, one launch axis, and two spin axes.
- Continuous values are decoded into physical controls according to the action schema's ranges and conversion rules.
- `SHOOT` covers both attempts on goal and defensive clearances. There is no separate `CLEAR` intent.

`IntentAction.from_array`, `IntentAction.move_only`, and `neutral_action` are public ways to construct correctly shaped actions. See [`action.py`](action.py) for the schema and constants.

For `P` players in one match, `IntentAction.from_array(intent, continuous)` expects shapes `(P,)` and `(P, 7)`, respectively. Intents must have an integer dtype other than Boolean; returned intents are `int32`. Continuous values become `float32` and are clipped to `[-1, 1]`. `NaN` and either infinity become zero; out-of-range integer intents become `MOVE`. Invalid intent dtypes or input shapes raise an exception.

The shapes of `move`, `force_to_ball`, `launch`, and `spin` are `(P, 2)`, `(P, 2)`, `(P,)`, and `(P, 2)`. Each non-zero two-axis control is decoded into an L2 unit direction and an L-infinity norm magnitude. `launch` maps from `[-1, 1]` to `[0, 1]`. These are normalised commands, not distances or velocities.

## State and roster

`State` is the dynamic carry updated throughout a match. It includes the ball, players, possession, restarts, score, clock ticks, and rule provenance. Observations, event receipts, and the rollout-invariant roster are passed separately.

`TeamRoster` and the realised roster contain player identities and abilities that persist during a rollout. The `reset_environment` function described in the [environment guide](../environment/README.md) creates a new match.

For one match, `state.players.position` and `velocity` each have shape `(P, 2)`; `state.ball.position` and `velocity` each have shape `(3,)`. Positions are in metres and velocities in metres per second; the ball's third coordinate is height. `state.attack_direction` specifies each team's attacking x-direction. The environment observation path converts these to team-relative coordinates for policies.

## Time resolution

The default `Timebase` uses an 80 Hz physics timestep and a 10 Hz control rate, so each control action lasts eight physics substeps. If you change `Timebase`, pass the same value to the match clock configuration and transitions.

## Transition paths

- `step_control`: physics, contact, and rule transitions for one control frame, without event receipts.
- `step_control_with_events`: the same transition with compact event receipts for evaluation and analysis.
- `step_control_replay`: applies stored contest and body-foul overrides and reports replay validity.
- `transition_match`: a match-aware transition that includes the clock, half-time, and end conditions.

Transition actions must have the roster's player axis, and transitions take an explicit PRNG key. Use the `advance_control` family in `messi.control_rollout` for time-axis rollouts and `advance_control_batch` for independent match batches. Consult those functions for multi-device mapping and return contracts.

`ContestOverride.foul_actor` can pin the offender in a replayed foul. If omitted, offender attribution uses the same event key as a normal transition; exact replay then requires the original key. An incompatible pinned offender makes `override_valid` false.

`step_control` and `advance_control` handle control-frame physics and rules. For half-time, match completion, and match rewards, use `transition_match` or the match-aware `make_managed_advance` path.

## Contact and fouls

`contest.py` resolves a geometrically eligible `CHALLENGE` against a verified ball carrier (`ContestPhysics`).

- **Outcome draw.** Each resolved challenge draws one outcome:
  - a foul, with neutral prior `tackle_foul_probability` 0.16 (times the 1.15 coverage multiplier, shifted by contact geometry);
  - otherwise a clean win (the challenger takes control), with context-shifted `tackle_success_probability` 0.17;
  - otherwise the ball is knocked loose, with `tackle_deflection_probability` 0.30;
  - otherwise nothing happens.
- **Offender.** When a foul occurs, the offender is judged separately from the challenger. The carrier's share of contest fouls is `carrier_foul_share` 0.12.
- **Penalty area.** With the ball in the challenger's own penalty area, the defender part of the foul probability is scaled by `penalty_area_defender_foul_scale` 0.15 and the carrier part by `penalty_area_carrier_foul_scale` 2.8. Location matters nowhere else, and body-collision fouls (`body_foul.py`) are not scaled by location.
- **Cards.** Contest fouls (`contest.challenge_card_probability`) and body fouls both draw a card. Once the offender holds a yellow, the card probability is multiplied by `card_probability_booked_scale` 0.572. The draws, the outcome and the offender do not change, and a straight red still needs a card first. Setting the scale to 1.0 makes cards independent of bookings.
- **Several challengers.** Within a physics substep, every eligible `CHALLENGE` against a verified carrier is resolved before the carrier's own touch.
  - Each challenger gets an independent outcome draw, in a Gumbel-perturbed order from the contact-selection score.
  - The first draw that changes the ball (foul, tackle, deflection, catch or parry) ends the contest. With two challengers whose success probabilities are `p1` and `p2`, the carrier keeps the ball with probability `(1 - p1)(1 - p2)`.
  - The carrier side's ordinary touch takes the substep only when every challenge fails.
  - `ContestResult.challenge_resolved` marks the challengers whose draw was used.
- **Loose balls.** A loose-ball race selects one player. Contested loose balls at foot height and at chest or head height use the duels below.

### Aerial duels

Aerial duels use `ContestPhysics.aerial_duel_*`. A duel starts when all of the following hold:

- the ball is loose (no verified carrier, no challenge, no goalkeeper hand);
- players can reach it only at chest or head height;
- a player of the other team will reach it within `aerial_duel_window_s` 0.1 s.

The winner is drawn (Gumbel-max) among the players in reach and those arriving, with logit `0.39 * [not the team of the last touch] - 1.41 * d`.

- `d` is the player's predicted closest horizontal approach to the ball within the window (straight-line relative motion).
- An arriving player counts only with ready recovery, an ordinary contact intent, and the ball at chest or head height at that moment.

What happens next:

- A winner already in reach touches now. A winner still arriving touches when he arrives, so nobody touches in this substep.
- Every other player of the duel gets a contact lock for the window. A beaten player at head height also pays the aerial recovery.
- With probability `aerial_duel_foul_probability` 0.04, the duel ends in a foul by the winner's best-placed rival on the winner. If the offender defends his own penalty area, the probability is multiplied by `penalty_area_defender_foul_scale`. Cards use the contest card model.
- A window of 0 restores the single-winner rule.
- The duel does not judge an offside player who only challenges for the ball.

The receipt's `aerial_duel_count` counts the substeps of a frame in which a duel decided the ball.

### Ground duels

Ground duels use `ContestPhysics.ground_duel_*` and work the same way for a loose ball at foot height.

- **Trigger:** players can reach the ball only with the foot, and a player of the other team who requested an ordinary contact will reach it, at most at pelvis height, within `ground_duel_window_s` 0.12 s.
- **Winner logit:** `2.0 * [in reach now] + 0.4 * [not the team of the last touch] - 2.8 * d`, with `d` as for aerial duels.
- **Touch and locks:** as in aerial duels.
- **Fouls:** none (`ground_duel_foul_probability` 0). Body-collision fouls still apply.
- **Receipt:** `ground_duel_count` counts the substeps in which a ground duel decided the ball.

Both duels draw from named random addresses (`RandomEvent.AERIAL_DUEL_*`, `GROUND_DUEL_*`) folded from the substep key, so the same seed and actions give the same duel. Contest overrides that name a winner bypass the duel.

### Pressure, collisions and goalkeeper challenges

- **Sustained pressure.** `pressure.py` tracks one defender who stays within challenge reach of both the ball and a verified carrier, from the front or side.
  - The uninterrupted duration is capped at two seconds.
  - Over that time the defender's clean-win probability (for a goalkeeper, the carrier-win probability) gains a logit bonus that grows linearly to 0.70; one second gives half of it.
  - Time alone never transfers possession or raises the foul probability.
  - Losing reach, changing defender or carrier, or leaving live play clears the duration.
- **Body collisions.**
  - Players collide as circles 0.341 m across, checked once per substep.
  - `collision.py` selects a realised body impact, and `body_foul.py` judges it separately.
  - A player who alone requests `CHALLENGE` can commit a foul even in a slow collision. Impact speed adjusts the foul probability but does not by itself identify the offender.
  - Contact with a goalkeeper who controls the ball by hand has a separate protection rule.
- **Charging.** A carrier who runs head-on into an opponent standing in the way commits a charging foul with probability sigmoid(−3.6) ≈ 2.7%. It applies below 5.5 m/s and only when:
  - the carrier closes faster than 1 m/s;
  - his heading is within about 37° of the contact normal;
  - the opponent is neither stepping in (own approach at most 1 m/s) nor challenging.

  Running past beside the opponent is not a charge.
- **Goalkeeper challenges.** A goalkeeper who challenges a carrier at the feet uses the same foul rule.
  - He wins the ball with `goalkeeper_carrier_win_probability` 0.75 (context ±0.8 logit).
  - Having won it, he holds the ball with probability `sigmoid((goalkeeper_catch_speed_midpoint_mps − v)/9.9)`, with the midpoint at 5.2 m/s.
- **Restarts after a foul.** `foul.py` decides the restart, including penalties. A confirmed foul clears the live possession claim and its last-contact provenance; the foul receipt keeps the offender and victim for reporting and replay.

The simulation does not represent individual feet or a referee's view of intent, and the foul probabilities are approximations. Policies decide for themselves whether to avoid risky challenges near their own goal.

## Contact recovery

After a contact, a player cannot touch the ball again for a while (`ContactResponsePhysics`). He can still move during that time; only a goalkeeper getting up after a dive is slowed (below).

| Lock | Value |
|---|---|
| Goalkeeper dive (`goalkeeper_dive_recovery_s`, times the stretch fraction) | 1.3 s |
| Aerial attempt (`aerial_attempt_recovery_s`, times the height fraction) | 0.5 s |
| Challenge (`challenge_recovery_s` + `max_lunge_extra_recovery_s` × lunge) | 0.08–0.50 s |
| Deliberate kick, repeat contact | 0.21 / 0.067 s |
| Possession lost to an opponent's contact (`possession_loss_lock_s`) | 0.5 s |

After the possession-loss lock, the dispossessed player stays off balance for `possession_loss_recovery_s` 2.0 s.

- During that time, each of his contact attempts (`CONTROL`, `PASS`, `SHOOT`, `CHALLENGE`) goes through only with a probability that rises linearly from `possession_loss_recovery_floor` 0 to 1.
- A failed draw is an attempt that does not happen: no touch and no foul.
- A passive body contact also gives the old owner this lock and recovery (`passive_contact_loss_lock`).

Only resolved challengers enter challenge recovery. A challenger that is never reached, because a teammate's challenge settled the ball first, keeps its recovery state. A rejected replay override applies no outcome but still charges recovery to every submitted challenge.

### Getting up after a dive

A dive also lowers the keeper's speed cap while the keeper gets up. Only the horizontal stretch counts (`goalkeeper_horizontal_effort`): a keeper who dives sideways lands on the ground, while one who jumps for a high ball lands on his feet.

Hands reach the ball as soon as it enters the envelope (instant reach), so the dive is only the stretch left after the keeper could have run:

- **A loose ball still coming in:** the keeper's distance from the ball's path, minus the ball radius, minus the distance he could run from rest before the ball's closest approach. The run uses the locomotion profile (`a(v) = A0 (1 − v/S0)`).
- **A stopped ball, or one moving away slower than the keeper's top speed:** no dive; the keeper walks to it.
- **A ball moving away faster, or a challenge at a carrier's feet:** the contact distance.

A dive of effort `e` sets a ground counter of `e × goalkeeper_dive_ground_s` (3.0 s). While `r` seconds of it remain, the speed cap is

`clip(max_speed − 3.0 m/s² × r, 2.0 m/s, max_speed)`

(`PlayerPhysics.getup_speed_gain_mps2`, `dive_floor_speed_mps`). The same effort scales the 1.3 s ball lock. Only the speed cap changes: the acceleration force still depends only on fatigue. `speed_limit_fraction` in the observation includes this cap.

The body turn limit is `PlayerPhysics.body_turn_rate_max_radps`, 8 rad/s.

## Ball-body touches

Every touch on the ball uses one collision law (`impact.py`).

- Along a contact normal, the ball (0.424 kg) collides with a body segment that has an effective mass `M`, a restitution `e` and a velocity.
- Friction across the normal is Coulomb, with coefficient 0.35.
- Only the coefficients change by body part:

| Segment | `M` (kg) | `e` strike / cushion | Segment speed limit |
| --- | --- | --- | --- |
| Foot | 1.8 | 0.74 / 0.55 | `kick_speed_max_mps / 1.41` = 24.7 m/s |
| Head | 10 | 0.70 | 5.1 m/s |
| Torso (chest) | 10 | 0.55 | 3.6 m/s |
| Goalkeeper hand | 2.9 | 0.70 | 9.2 m/s |

- **Strikes** (kicks, headers, chest and challenge redirects, parries) move the segment along the normal at `power × limit`.
  - The normal is oriented so the ball leaves in the requested direction.
  - A ball arriving toward the player returns faster than one at rest. A ball moving away faster than the segment cannot be pushed.
  - With zero power, the touch is a passive block facing the body.
  - Foot strikes keep a 34.76 m/s kick envelope.
- **Cushioned control** (`CONTROL`, and `CHALLENGE` wins by foot or chest) chooses the segment speed that produces the requested velocity. The touch is deterministic: it succeeds whenever the segment can reach that speed. There is no execution error or random miscontrol; touches follow the action.
- **Passive hits** use the same law with zero segment speed and a horizontal normal from the body axis.
  - For a passing ball, a player is one vertical cylinder (`PassiveContactPhysics.body_radius_m`, 0.26 m) from the ground to the top of the head.
  - There is no gap between the legs: the `nutmeg` receipt stays in the schema but never fires.
  - A hit in the top 0.2 m of the player's height is a head contact. Below half the height the foot coefficients apply; in between, the torso coefficients.
  - Only entries from outside count, so a ball inside two overlapping bodies cannot bounce between them indefinitely.

### Goalkeeper hands

- **Hold or parry.** When a goalkeeper's hands reach a loose ball or a shot, the keeper holds it with probability `sigmoid(2.451 − 0.677·reach − 0.794·height + 3.124·ln t)`. Otherwise he parries, following the collision law above.
  - `reach` is the keeper's horizontal distance from the ball's path (m).
  - `height` is the ball's height (m).
  - `t` is the time from the last touch by any player until the ball reaches its closest approach to the keeper (s, at least 0.05). `PossessionState.touch_age_substeps` counts the part since the last touch.
- **Reach.** The horizontal hand reach grows with the time `t` since the ball was last touched (`goalkeeper_hand_reach`): `clip(3.39 + 1.25 ln t, 0.5, 3.0)` m.

| Time (s) | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | ≥ 0.75 |
|---|---|---|---|---|---|---|---|---|
| Reach (m) | 0.5 | 0.51 | 1.37 | 1.88 | 2.24 | 2.52 | 2.75 | 3.0 |

For a `CHALLENGE` at a carrier's feet, the reach stays at `goalkeeper_radius_m` (2.0 m).

## Ball on the turf

A ball on the turf slows by the turf deceleration `D(v)` (`BallPhysics.rolling_deceleration_knots_mps2`), whether it is rolling or still skidding after a flat strike.

- Coulomb friction (μ = 0.35) converts slip into spin. It slows the ball further only when μg exceeds `D(v)`, which happens below about 7 m/s.
- Aerodynamic drag is folded into `D(v)`, so no separate drag is applied on the ground.

| Speed (m/s) | 3 | 6 | 9 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| D(v) (m/s², approx.) | 1.0 | 1.7 | 6.0 | 7.9 | 9.7 | 13.3 |

## Ball bouncing on the turf

A ball that lands faster than `ground_settle_speed_mps` (0.5 m/s) leaves with vertical speed `e·|v_z|`; slower landings settle on the turf. In both cases friction acts as a Coulomb grip–slip impulse:

- The contact point slides at `s = v_h + ω × r_c`, which includes spin.
- Stopping that slip would take a horizontal velocity change of `k/(1 + k)·|s|`, with `k = I/(m r²)` (see "Ball inertia"). The ball grips only `1 + e_x` times that.
- Friction cannot exceed `μ` times the normal impulse `(1 + e)|v_z|`.
- The same impulse at the contact point changes the spin, so backspin loses more speed and topspin less.

| Coefficient | Value |
|---|---|
| `restitution` `e` | 0.75 |
| `ground_slide_friction` `μ` | 0.35 |
| `bounce_tangential_restitution` `e_x` | −0.326 |

Goal-frame contacts use the same impulse with their own coefficients (`GoalFramePhysics`).

## Ball spin

Spin perpendicular to the path turns the ball with lift coefficient `C_L = 0.325·tanh(S/0.21)`, where `S = r|ω⊥|/v` (`lift_coefficient_limit`, `lift_spin_scale`). Kick spin is limited to 150 rad/s.

On the turf, sidespin curls a ball only through air. The ground step uses the same lift law:

- `S` counts the whole spin perpendicular to the path, rolling topspin included.
- Only the horizontal share `ω_z/|ω⊥|` turns the path.
- The friction step then spins the ball up about its new path, so a rolling ball keeps `1/(1 + k)` of the turn.

### Ball inertia

`inertia_ratio` `k = I/(m r²)` is 0.613, below the thin-shell 2/3 because a real ball has a thick carcass and bladder. `k` enters wherever friction acts at the ball's surface: turf bounce, slip-to-roll on the ground, goal-frame contacts, body touches (`impact.py`), the keeper's catch, and the built-in policy's predictions.

### Spin decay in the air

Air friction on the spinning surface applies a torque `ρ A r C_M v²`, with `C_M = β·S`. The spin therefore decays at

`β ρ π r² |v| / (k m)` per second,

which is a fixed fraction per metre flown. `air_spin_torque_slope` `β` is 0.026: in flight the ball loses about 4.4% of its spin every 10 m.

## Goal frame

Posts and crossbar are 0.12 m cylinders (`GoalFramePhysics`). A hit uses the same Coulomb grip–slip impulse as a turf bounce, with friction 0.35. The normal restitution falls with the normal impact speed `v_n`:

`e(v_n) = clip(0.88 − 0.007·v_n, 0.62, 0.88)`

This gives 0.84 at 6 m/s, 0.78 at 15 m/s, 0.74 at 20 m/s and 0.67 at 30 m/s.

## Player acceleration

A player's velocity change in a physics substep is bounded by an ellipse aligned with the current direction of motion (`PlayerPhysics`).

- The lateral (8.46 m/s²) and braking (10.51 m/s²) semi-axes are constant.
- The forward semi-axis follows the acceleration–speed profile `a(v) = A0 · (1 − v / S0)`:
  - `A0` is `forward_acceleration_mps2`, 7.95 m/s².
  - `S0` is `theoretical_top_speed_ratio` (1.085) times the speed limit.
- The speed limit is the player's `max_speed` after the stamina reduction, so a tired player reaches a lower top speed with the same time constant.
- Each substep applies the exact gain of this law, so a straight sprint from rest follows `v(t) = S0 (1 − exp(−A0 t / S0))` at any time step. A player with the default mean 8.9 m/s top speed reaches 95% of it after 2.5 s and 99% after 3.0 s.

## Player attributes

`RosterSampling` draws missing attributes.

- `max_speed`, the top speed of a rested player:
  - outfield: a Gaussian with mean 8.9 m/s and SD 0.40 m/s, clipped to 3.0–10.5 m/s;
  - goalkeepers: 8.5 ± 0.40 m/s.
- `height` sets the pelvis and torso bands for foot and chest contacts.
- `reach_height` is the highest point a player can touch: the head for an outfielder, the hands for a goalkeeper. A missing `reach_height` is drawn as `height` plus a margin.

| | Height (m) | Reach margin (m) | Ball-centre ceiling for the mean player |
|---|---|---|---|
| Outfield | 1.82 ± 0.06 | 0.90 ± 0.08 | 2.83 m |
| Goalkeeper | 1.89 ± 0.05 | 1.05 ± 0.08 | 3.05 m |

## Player stamina

`effective_speed_limit` multiplies `max_speed` by two fractions, one for each stamina type. Fatigue also scales the force end of the acceleration profile (`A0`) by the same total fraction, so a tired player has both a lower top speed and less push.

### Long stamina (`LongStamina`)

Long stamina drains with a match workload and never recovers within a match.

- The workload is a rest term of 0.12 plus running-speed, sprinting (above 5.5 m/s) and acceleration terms.
- Below 0.2 the drain slows exponentially, so stamina approaches `end_frac` (0.05) without reaching 0.
- The sustained fraction is `vmax_floor + (1 − vmax_floor) · S_long`, with `vmax_floor` 0.968.
- `reference_workload` 0.83 is a typical full-match workload: a player who carries it for a whole match ends near depletion, about 3% slower at top speed.

### Short stamina (`ShortStamina`): two stores

Short stamina is `S = (1 − w) · F + w · R`, with `w = slow_fraction` 0.80.

- **Draining:** running faster than `depletion_speed_frac` (0.78) of the sustained speed, and accelerating, drain both stores at the same rate. `depletion_s` is 18 s: running at full speed for 18 s empties a store.
- **Recovery:** each store recovers toward 1 with its own time constant. Recovery slows as the player runs faster and stops above 0.70 of the sustained speed.
  - The fast store `F` uses `recovery_tau_s` 31.7 s (half-time 22 s).
  - The slow store `R` uses `slow_recovery_tau_s` 420 s (half-time 291 s).
- **Effect on speed:** the speed cap is untouched while `S` is above `headroom_knee` (0.55). Below it, the cap falls smoothly to `vmax_floor` (0.70) at `S = 0`.

**Boundaries:**
- At half-time, both stores recover by the closed-form solution over `halftime_interval_s`.
- A substitute enters with both stores full.
- While the ball is dead before a restart, both stores are frozen.
- If `S` is set directly (as in scripted scenes), `R` is moved into the range that agrees with that `S`, and `S` is kept.
- Policies observe `S` (`stamina_short`), both stores (`stamina_short_fast`, `stamina_short_slow`), long stamina, and the current speed cap as a fraction of `max_speed` (`speed_limit_fraction`, which also includes the cap after a goalkeeper dive). All are in [0, 1] and are not rescaled by normalisation.

## Module map

| Area | Main files |
| --- | --- |
| Actions, state, time | `action.py`, `action_mapping.py`, `state.py`, `timebase.py`, `randomness.py` |
| Rosters and player movement | `roster.py`, `formation.py`, `movement.py`, `player_step.py`, `stamina.py` |
| Ball, contact, collisions | `ball.py`, `ball_events.py`, `impact.py`, `goal_frame.py`, `contact.py`, `contact_response.py`, `collision.py`, `passive_contact.py`, `contest.py`, `pressure.py` |
| Match rules and restarts | `boundary.py`, `offside.py`, `foul.py`, `body_foul.py`, `discipline.py`, `restart.py`, `restart_retouch.py`, `goalkeeper.py`, `rule_arbitration.py` |
| Control-frame integration | `transition.py` |

Consult each module's public API and implementation for detailed defaults, boundary handling, and failure behaviour.
