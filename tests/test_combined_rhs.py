"""Слитная правая часть ОДУ совпадает с суммой отдельных сил."""

import itertools

import numpy as np
import pytest

import force_helpers
from orbitguard import models
from orbitguard.forces import combined, drag, gravity, third_body
from orbitguard.propagation import accel_central

SEPARATE = (("j2", gravity.accel_j2), ("drag", drag.accel_drag),
            ("moon", third_body.accel_moon), ("sun", third_body.accel_sun))


@pytest.mark.parametrize("flags", itertools.product((False, True), repeat=4))
def test_matches_sum_of_forces(flags):
    """Для любых наборов сил расхождение — на уровне округления."""
    forces = models.ForceModel(**dict(zip(("j2", "drag", "moon", "sun"),
                                          flags)))
    obj = force_helpers.satellite()
    ctx = models.ForceContext(force_helpers.EPOCH, obj, forces)
    rhs = combined.make_rhs(force_helpers.EPOCH, obj, forces)
    rng = np.random.default_rng(7)
    for t_s in (0.0, 3_600.0, 86_400.0):
        state = force_helpers.circular_state() + rng.normal(
            0, [1e4] * 3 + [10] * 3)
        r_m, v_mps = state[:3], state[3:]
        expected = accel_central(t_s, r_m, v_mps, ctx)
        for name, accel in SEPARATE:
            if getattr(forces, name):
                expected = expected + accel(t_s, r_m, v_mps, ctx)
        got = rhs(t_s, state)
        np.testing.assert_array_equal(got[:3], v_mps)
        np.testing.assert_allclose(got[3:], expected, rtol=1e-13, atol=0)


def test_zero_radius_raises():
    """Нулевой радиус — ошибка распространения, как в accel_central."""
    obj = force_helpers.satellite()
    rhs = combined.make_rhs(force_helpers.EPOCH, obj, models.ForceModel())
    with pytest.raises(models.PropagationError):
        rhs(0.0, np.zeros(6))
