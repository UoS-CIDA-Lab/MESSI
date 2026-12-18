"""Pressure-only receiver attention and protected fullback/wing rotations in SI."""
import jax.numpy as jnp


def steer(force, relative, velocity, eligible, enabled):
    """Attend to onside receivers near the current kick ray, preserving its length."""
    norm = jnp.linalg.norm(force)
    ray = force / jnp.maximum(norm, 1.e-6)
    distance = jnp.linalg.norm(relative, axis=1)
    lead = jnp.clip(distance / 15., .15, .75)
    future = relative + lead[:, None] * velocity
    keys = future / jnp.maximum(jnp.linalg.norm(future, axis=1, keepdims=True), .01)
    alignment = keys @ ray
    allowed = eligible & (distance >= 4.) & (distance <= 24.) & (alignment > .975)
    logits = 90. * (alignment - 1.) - .035 * distance
    weight = jnp.where(allowed, jnp.exp(logits), 0.)
    aim = (weight @ keys) / jnp.maximum(weight.sum(), 1.e-6)
    cross = ray[0]*aim[1] - ray[1]*aim[0]
    delta = jnp.clip(.45*jnp.arctan2(cross, jnp.maximum(ray @ aim, .01)), -.06, .06)
    c, s = jnp.cos(delta), jnp.sin(delta)
    rotated = c * force + s * jnp.stack([-force[1], force[0]])
    use = enabled & allowed.any() & (norm > .01) & (jnp.abs(delta) > 1.e-4)
    # Do not clip power on a saturated component.
    return jnp.where(use & (jnp.abs(rotated) <= 1.).all(), rotated, force)


def pressure_pass(action, ctx, obs, enabled):
    row = jnp.argmax(obs.valid)
    v = obs.players.relative_velocity[row, ctx["slots"]] + obs.self_state.velocity[row]
    passer = jnp.argmax(ctx["held"])
    target = (ctx["build"] & ctx["pressure"] & ctx["held"] & ctx["field"] & (action.intent == 2))
    eligible = ctx["clear"] & ~ctx["held"] & ctx["field"] & ~ctx["offside"]
    f = action.force_to_ball
    aimed = steer(f[passer], ctx["pos"]-ctx["ball"], v, eligible, enabled & target[passer])
    corrected = jnp.where(target[:, None], aimed, f)
    return action._replace(force_to_ball=corrected), target.any(), jnp.any(corrected != f)


def rotate(action, anchors, ctx, enabled):
    """One outside runner, a short wide return option and a covering midfielder."""
    pos, ball = ctx["pos"], ctx["ball"]
    x, y = pos[:, 0], pos[:, 1]
    side = jnp.where(ball[1] >= 0., 1., -1.)
    flank = anchors[:, 1] * side >= 16.
    wide = jnp.abs(anchors[:, 1]) >= 16.
    back = wide & (anchors[:, 0] < -25.)
    wing = wide & (anchors[:, 0] > -16.)
    free = ctx["field"] & ~ctx["held"] & ~ctx["offside"] & (action.intent == 0)
    central = ctx["field"] & ~ctx["held"] & (x < ball[0]-3.) & (jnp.abs(y)<17.)
    pivot = free & ~wide & (anchors[:, 0] >= -25.) & (anchors[:, 0] < 0.)
    pivot_cost = jnp.abs(x-(ball[0]-9.)) + jnp.abs(y-12.*side)
    idx = jnp.arange(len(x))
    pivot &= idx == jnp.argmin(jnp.where(pivot, pivot_cost, jnp.inf))
    runner = free & flank & back
    runner &= idx == jnp.argmin(jnp.where(runner, ctx["dist"], jnp.inf))
    partner = free & flank & wing
    partner &= idx == jnp.argmin(jnp.where(partner, ctx["dist"], jnp.inf))
    live = enabled & ctx["control"]
    pair = (live & ~ctx["pressure"] & (ball[0] > -12.) & (ball[0] < 35.)
            & (jnp.abs(ball[1]) > 4.) & runner.any() & partner.any() & pivot.any())
    supported = (central & ~runner & ~partner).sum() >= 2
    overlap = pair & supported
    # Clear short outlets stay stationary during deep build-up.
    expand = (live & free & (wing | back) & (jnp.abs(y) < jnp.where(wing, 22., 19.))
              & ~(ctx["build"] & ctx["clear"] & (ctx["dist"] < 14.)))
    forward = overlap & runner
    check = overlap & partner
    fill = pair & pivot
    tx = jnp.where(forward, ball[0]+8., jnp.where(check, ball[0]-2., jnp.where(fill, ball[0]-9., x)))
    ty = jnp.sign(anchors[:, 1])*jnp.where(wing, 27., 24.)
    ty = jnp.where(forward, 28.*side, jnp.where(check, 21.*side, jnp.where(fill, 12.*side, ty)))
    delta = jnp.stack([tx-x, ty-y], axis=1)
    unit = delta / jnp.maximum(jnp.linalg.norm(delta, axis=1, keepdims=True), 1.)
    mask = expand | forward | check | fill
    gain = jnp.where(forward | check | fill, .72, .46)
    move = jnp.where(mask[:, None], action.move + gain[:, None]*(unit-action.move), action.move)
    return action._replace(move=move), mask, overlap, fill.any()


def flank_state(anchors, ctx):
    """Measure observed depth reversals on each flank, independent of commands."""
    pos, ball = ctx["pos"], ctx["ball"]
    side = jnp.array([-1., 1.])
    flank = (anchors[:, 1, None]*side >= 16.) & ctx["field"][:, None]
    back = flank & (anchors[:, 0, None] < -25.)
    wing = flank & (anchors[:, 0, None] > -16.)
    bx = jnp.max(jnp.where(back, pos[:, 0, None], -99.), axis=0)
    wx = jnp.max(jnp.where(wing, pos[:, 0, None], -99.), axis=0)
    live = ctx["control"] & back.any(0) & wing.any(0)
    gap = jnp.where(live, bx-wx, 0.)
    replacement = (ctx["field"][:, None] & ~ctx["held"][:, None] & ~back
                   & (pos[:, 0, None] < ball[0]-3.) & (pos[:, 1, None]*side > 5.)
                   & (pos[:, 1, None]*side < 24.))
    vacancy = live & (bx > ball[0]) & (ball[0] > -6.)
    return jnp.concatenate([gap, vacancy, vacancy & replacement.any(0)])
