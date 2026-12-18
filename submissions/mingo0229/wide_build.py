"""Possession-only width, staggered fullbacks and an escape-then-switch preference.

All geometry is computed from our public observations in the attacking frame.
The phase memory is (ticks remaining, original ball side, original carrier).
"""
import jax.numpy as jnp

CONFIG = ("pass_macro_value_scale", "pass_distance_penalty_per_m", "backward_pass_penalty",
          "quick_relay_probability", "pass_lateral_penalty", "continuation_value_gain")
INITIAL = (0, 0, -1)


def situation(obs, roster, memory):
    row = jnp.argmax(obs.valid)
    indices = obs.self_state.player_index.clip(0, roster.team_id.shape[0]-1)
    players = obs.players
    pos = obs.self_state.position[row] + players.relative_position[row]
    ball = obs.self_state.position[row] + obs.ball.relative_state[row, :2]
    own = roster.team_id == roster.team_id[indices[row]]
    active = players.on_pitch[row] & ~players.sent_off[row]
    field = active & own & ~roster.is_goalkeeper
    opp = active & ~own
    live = obs.valid.any() & obs.ball.live[row] & (obs.restart.kind[row] == 0)
    held = players.possessor[row] & active
    control = live & (field & held).any()
    carrier = jnp.argmax(held).astype(jnp.int32)
    dist = jnp.linalg.norm(pos - ball, axis=1)
    pressure = control & (((opp & (dist < 6.)).sum() >= 2) | (opp & (dist < 2.8)).any())
    side = jnp.sign(ball[1]).astype(jnp.int32)
    ttl, source, sender = memory
    reset = ~live | (held & ~own).any()
    mark = pressure & (jnp.abs(ball[1]) > 5.)
    ttl = jnp.where(reset, 0, jnp.where(mark, 60, jnp.maximum(0, ttl-1)))
    source = jnp.where(mark, side, source)
    sender = jnp.where(mark, carrier, sender)
    escaped = (ttl > 0) & (sender != carrier)
    origin = jnp.where(escaped, source, side)
    # Only relax the switch cost if there is an unmarked, onside far-side target.
    sep = jnp.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    space = jnp.min(jnp.where(opp[None, :], sep, 999.), axis=1)
    free = field & ~held & ~players.offside[row] & (space > 4.)
    far = free & (pos[:, 1]*origin < -13.) & (dist < 39.) & (pos[:, 0] >= ball[0]-6.)
    switch = control & ~pressure & (ball[0] > -25.) & far.any() & (escaped | (jnp.abs(ball[1]) > 11.))
    build = control & (ball[0] < 0.)
    outlet = field & ~held & ~players.offside[row] & (space > 2.8) & (dist > 4.) & (dist <= 17.)
    return (ttl, source, sender), dict(control=control, build=build, pressure=pressure, switch=switch,
        escaped=escaped & switch, outlet=outlet.any(), ball=ball, slots=indices, field=field[indices] & obs.valid,
        held=held[indices], dist=dist[indices], offside=players.offside[row,indices], pos=pos[indices])


def adjust_values(tactics, config, indices, ctx, spacing, passing):
    """Use the original CF2 pass planner, including legality and lane evaluation."""
    build = ctx["build"] & passing
    escape = ctx["pressure"] & ctx["outlet"] & passing
    switch = ctx["switch"] & passing
    width = spacing & ctx["control"]
    value = tactics.at[3].set(jnp.where(width, 1.23, tactics[3]))
    value = value.at[1].set(jnp.where(switch, .24, jnp.where(width, .105, tactics[1])))
    value = value.at[8].set(jnp.where(build, 3.0, tactics[8]))
    old = config[indices]
    macro = jnp.where(escape, .34, jnp.where(switch, .285, jnp.where(build & ctx["outlet"], .24, old[0])))
    distance = jnp.where(escape, .038, jnp.where(switch, .019, jnp.where(build, .034, old[1])))
    back = jnp.where(escape, .12, jnp.where(build, .22, old[2]))
    relay = jnp.where(escape, .26, jnp.where(switch, .19, old[3]))
    lateral = jnp.where(switch, old[4]*.55, old[4])
    continuation = jnp.where(escape | switch, .09, old[5])
    return value, config.at[indices].set(jnp.stack([macro, distance, back, relay, lateral, continuation]))


def spread(action, anchors, ctx, enabled):
    pos, ball = ctx["pos"], ctx["ball"]
    usable = ctx["field"] & ~ctx["held"] & ~ctx["offside"] & (action.intent == 0)
    sign = jnp.sign(anchors[:, 1])
    wide = jnp.abs(anchors[:, 1]) >= 16.
    back = wide & (anchors[:, 0] < -25.)
    wing = wide & (anchors[:, 0] > -16.)
    # The closest two supports stay available for the short outlet.
    ranks = jnp.argsort(jnp.argsort(jnp.where(ctx["field"] & ~ctx["held"], ctx["dist"], 999.)))
    close = (ctx["dist"] < 10.) & (ranks < 2)
    crowded = (ctx["dist"] < 12.) & (ranks >= 2)
    cover = ctx["field"] & ~ctx["held"] & (pos[:,0] < ball[0]-3.)
    ball_side = (sign*ball[1] > 5.)
    candidate = usable & back & ball_side & ~close & (ball[0] > -12.) & ~ctx["pressure"]
    chosen = jnp.argmin(jnp.where(candidate, ctx["dist"], 999.))
    advance = candidate & (jnp.arange(len(pos)) == chosen) & (cover.sum()-cover.astype(jnp.int32) >= 3)
    far_back = back & ~ball_side
    x = jnp.where(advance, jnp.minimum(ball[0]+3., 24.), pos[:,0])
    x = jnp.where(far_back, jnp.minimum(pos[:,0], jnp.maximum(-36., ball[0]-8.)), x)
    y = sign*jnp.where(wing, 29., jnp.where(back, 25., 17.))
    outward = jnp.where(jnp.abs(sign)>0, sign, jnp.where(pos[:,1] >= ball[1], 1., -1.))
    y = jnp.where(~(back | wing), pos[:,1]+outward*7., y)
    delta = jnp.stack([x-pos[:,0], jnp.clip(y,-30.,30.)-pos[:,1]], -1)
    unit = delta/jnp.maximum(jnp.linalg.norm(delta,axis=-1,keepdims=True), 1.)
    spread_wide = (wing | back) & (jnp.abs(pos[:,1]) < jnp.abs(y)-1.)
    recover = far_back & (x < pos[:,0]-1.)
    mask = enabled & ctx["control"] & usable & ~close & (crowded | spread_wide | advance | recover)
    mix = jnp.where(advance | recover, .44, jnp.where(crowded, .42, .32))
    move = action.move + mix[:,None]*(unit-action.move)
    return action._replace(move=jnp.where(mask[:,None],move,action.move)), mask, advance & mask
