"""Сплюснутость Земли (J2), OG-13.

Эталоны: invariants.j2_accel_mps2, invariants.j2_raan_rate_radps.
"""

import numpy as np
import pytest

import force_helpers
import invariants
import reference_orbits
from orbitguard import constants, models
from orbitguard.api import propagate
from orbitguard.forces import gravity

J2_ON = models.ForceModel(j2=True)
FAST = models.Numerics(rtol=1e-11, max_step_s=60.0)


def _ctx() -> models.ForceContext:
    """Контекст с включённым J2.

    Returns:
        Контекст сил.
    """
    return force_helpers.context(force_helpers.satellite(), J2_ON)


def test_constants_match_reference_model():
    """Константы J2 совпадают с независимым эталоном тестов (EGM2008)."""
    assert constants.J2_EARTH == reference_orbits.J2
    assert constants.J2_REFERENCE_RADIUS_M == reference_orbits.R_EARTH_GRAV_M


@pytest.mark.parametrize("r_m", [
    [7.0e6, 0.0, 0.0], [0.0, 0.0, 7.0e6], [4.0e6, -3.0e6, 5.0e6],
])
def test_j2_accel_matches_reference_formula(r_m):
    """accel_j2 совпадает с эталонной формулой из PHYSICS.md."""
    r_m = np.array(r_m)
    expected = invariants.j2_accel_mps2(
        r_m, reference_orbits.MU_EARTH_M3PS2, reference_orbits.J2,
        reference_orbits.R_EARTH_GRAV_M,
    )
    actual = gravity.accel_j2(0.0, r_m, np.zeros(3), _ctx())
    np.testing.assert_allclose(actual, np.ravel(expected), rtol=1e-12)


def test_j2_accel_is_gradient_of_potential():
    """Ускорение равно −∇V_J2 (численная производная потенциала)."""
    r_m = np.array([4.0e6, -3.0e6, 5.0e6])
    step_m = 1.0
    gradient = np.zeros(3)
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = step_m
        plus, minus = (invariants.j2_potential_energy_m2ps2(
            (r_m + sign * shift)[None, :], constants.MU_EARTH_M3_S2,
            constants.J2_EARTH, constants.J2_REFERENCE_RADIUS_M,
        )[0] for sign in (1, -1))
        gradient[axis] = (plus - minus) / (2 * step_m)
    actual = gravity.accel_j2(0.0, r_m, np.zeros(3), _ctx())
    np.testing.assert_allclose(actual, -gradient, rtol=1e-6)


@pytest.fixture(scope="module")
def one_day():
    """Траектория МКС-подобной орбиты на сутки с J2.

    Returns:
        IntegratedTrajectory: Траектория RK45.
    """
    return propagate(force_helpers.satellite(), force_helpers.EPOCH,
                     (0, 86_400.0), J2_ON, numerics=FAST)


def test_raan_drift_matches_analytic(one_day):
    """Средний дрейф узла за сутки совпадает с dΩ/dt."""
    h_m2ps = invariants.specific_angular_momentum_m2ps(one_day.states)
    raan_rad = np.unwrap(np.arctan2(h_m2ps[:, 0], -h_m2ps[:, 1]))
    # Линейная подгонка усредняет короткопериодические колебания узла.
    rate_radps = np.polyfit(one_day.t_s, raan_rad, 1)[0]
    expected = invariants.j2_raan_rate_radps(
        force_helpers.SMA_M, 0.0, force_helpers.INCLINATION_RAD,
        constants.MU_EARTH_M3_S2, constants.J2_EARTH,
        constants.J2_REFERENCE_RADIUS_M,
    )
    assert np.degrees(expected) * 86_400 == pytest.approx(-5.0, abs=0.3)
    assert rate_radps == pytest.approx(expected, rel=1e-2)


def test_energy_with_j2_conserved(one_day):
    """Энергия с потенциалом J2 сохраняется."""
    energy = invariants.specific_energy_j2_m2ps2(
        one_day.states, constants.MU_EARTH_M3_S2, constants.J2_EARTH,
        constants.J2_REFERENCE_RADIUS_M,
    )
    # Вклад J2 в энергию ~1e-3; остаток — численный дрейф RK45 за сутки.
    assert invariants.max_relative_drift(energy) < 1e-7


def test_z_angular_momentum_conserved(one_day):
    """z-компонента момента импульса сохраняется."""
    h_z = invariants.specific_angular_momentum_m2ps(one_day.states)[:, 2]
    assert invariants.max_relative_drift(h_z) < 1e-8


def test_disabled_j2_matches_two_body():
    """С выключенным J2 результат совпадает с двухтельным."""
    obj = force_helpers.satellite()
    period_s = reference_orbits.orbital_period_s(force_helpers.SMA_M)
    trajectory = propagate(obj, force_helpers.EPOCH, (0, period_s),
                           models.ForceModel())
    np.testing.assert_allclose(trajectory.states[-1], obj.state0,
                               atol=1e-2)
    with_j2 = propagate(obj, force_helpers.EPOCH, (0, period_s), J2_ON)
    shift_m = np.linalg.norm(with_j2.states[-1, :3] - obj.state0[:3])
    assert shift_m > 1_000.0
