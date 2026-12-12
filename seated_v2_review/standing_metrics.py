"""Common physical definition of upright wheel-supported balance."""


def upright(wheels, belly, forbidden, clearance, height, roll_pitch, angular_rate, *, strict=True):
    each, combined = (.12, .55) if strict else (.02, .50)
    return ((wheels.amin(1) >= each) & (wheels.sum(1) >= combined)
            & ~belly & ~forbidden & ((clearance - height).abs() <= .025)
            & (roll_pitch.abs().amax(1) <= .13962634)
            & (angular_rate[:, :2].abs().amax(1) <= .5))


def held(best_samples, ms, sample_ms=10):
    """Count elapsed intervals, so a single sample represents zero elapsed time."""
    return best_samples >= ms + sample_ms


def forward_check(check, instance, samples, *, enforce_forward):
    if enforce_forward:
        return check(instance, samples)
    scoring = samples.clone()
    scoring[:, 13] = 0.
    return check(instance, scoring)
