"""A conservative second trial for CF2. Public SI inputs, attack-relative axes."""
import jax.numpy as jnp

if __package__:
    from . import wide_build as W
else:
    import wide_build as W


def lanes(delta, defenders, active):
    """Return the nearest marker and perpendicular clearance for each potential receiver."""
    length_sq = jnp.maximum(jnp.sum(delta**2, axis=-1), .01)
    fraction = (delta @ defenders.T) / length_sq[:, None]
    inside = active & (fraction > .08) & (fraction < .95)
    gap = defenders - fraction[:, :, None]*delta[:, None]
    gap_sq = jnp.sum(gap**2, axis=-1)
    marker = jnp.linalg.norm(delta[:, None]-defenders, axis=-1)
    closest = jnp.argmin(jnp.where(inside, gap_sq, 1.e6), axis=1)
    return (jnp.min(jnp.where(active, marker, 999.), axis=1),
            jnp.sqrt(jnp.min(jnp.where(inside, gap_sq, 1.e6), axis=1)),
            gap[jnp.arange(len(delta)), closest])


def situation(obs, roster, memory):
    memory, ctx = W.situation(obs, roster, memory)
    row = jnp.argmax(obs.valid)
    active = obs.players.on_pitch[row] & ~obs.players.sent_off[row]
    opponents = active & (roster.team_id != roster.team_id[ctx["slots"][row]])
    defenders = obs.players.relative_position[row] - obs.ball.relative_state[row, :2]
    delta = ctx["pos"] - ctx["ball"]
    space, clearance, blocker = lanes(delta, defenders, opponents)
    free = ctx["field"] & ~ctx["offside"] & ~ctx["held"]
    clear = free & (space > 2.8) & (clearance > 1.6)
    close = (ctx["dist"] > 4.) & (ctx["dist"] <= 17.)
    source = jnp.where(ctx["escaped"], memory[1], jnp.sign(ctx["ball"][1]))
    far = (ctx["pos"][:, 1]*source < -13.) & (delta[:, 0] >= -5.) & (ctx["dist"] < 36.)
    switch = ctx["switch"] & (clear & far & (clearance > 2.) & (space > 5.)).any()
    pressure = ctx["pressure"] & ((opponents & (jnp.linalg.norm(defenders, axis=1) < 6.)).sum() >= 2)
    return memory, {**ctx, "clear": clear, "blocked": free & close & (clearance <= 1.6),
                    "blocker": blocker, "outlet": (clear & close).any(),
                    "trapped": pressure, "switch": switch, "escaped": switch & ctx["escaped"]}


def adjust_values(tactic, config, indices, ctx, passing):
    # Do not change ordinary play or ask for an early cross-field ball from deep.
    escape = passing & ctx["trapped"] & ctx["outlet"] & (ctx["ball"][0] < 15.)
    switch = passing & ctx["switch"] & (ctx["ball"][0] > -15.)
    old = config[indices]
    short = jnp.array([.245, .037, .24, .135, old[4], .06])
    wide = jnp.array([.27, .017, old[2], .15, old[4]*.5, .075])
    vector = jnp.where(escape, short, jnp.where(switch, wide, old))
    updated = tactic.at[1].set(jnp.where(switch, .21, tactic[1]))
    return updated, config.at[indices].set(vector)


def support(action, anchors, ctx, enabled):
    """Keep nearby receivers available and limit the width correction in our third."""
    p, b = ctx["pos"], ctx["ball"]
    moved, mask, advance = W.spread(action, anchors, ctx, enabled)
    weak = anchors[:, 1]*b[1] < 0.
    wing = (jnp.abs(anchors[:, 1]) >= 16.) & (anchors[:, 0] > -16.)
    deep = b[0] < -17.5
    # A fullback is allowed forward only with two central covering players as well.
    central = (ctx["field"] & ~ctx["held"] & (p[:, 0] < b[0]-3.) & (jnp.abs(p[:, 1]) < 17.))
    covered = central.sum()-central.astype(jnp.int32) >= 2
    advance = advance & covered & (b[0] > -6.) & (b[0] > p[:, 0])
    keep = (weak | wing | advance | (ctx["dist"] <= 11.)) & (~deep | (weak & wing))
    mask = mask & keep & (~ctx["clear"] | (ctx["dist"] > 15.)) & ((anchors[:, 0] > -25.) | weak | advance)
    weight = jnp.where(deep, .40, .66)
    move = jnp.where(mask[:, None], action.move+weight*(moved.move-action.move), action.move)
    # One screened midfielder steps across the marker's shadow. Do not pull a CB
    # out of cover, or displace the near outlets which already have a clear lane.
    usable = (enabled & ctx["trapped"] & ctx["build"] & ctx["blocked"] &
              (action.intent == 0) & (anchors[:, 0] > -25.) & (jnp.abs(p[:, 1]) < 29.))
    selected = jnp.argmin(jnp.where(usable, ctx["dist"], 999.))
    step = usable & (jnp.arange(len(p)) == selected)
    perp = (p-b)[:, ::-1] * jnp.array([-1., 1.])
    sign = jnp.where(jnp.sum(perp*ctx["blocker"], axis=1) > 0, -1., 1.)
    direction = perp * (sign/jnp.maximum(ctx["dist"], 1.))[:, None]
    move = jnp.where(step[:, None], .72*action.move+.28*direction, move)
    return action._replace(move=move), mask | step, advance & mask
