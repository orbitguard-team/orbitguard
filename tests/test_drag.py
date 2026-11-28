"""Сопротивление атмосферы, OG-14.

Эталон: invariants.circular_decay_rate_mps.
"""

import dataclasses

import numpy as np
import pytest

import force_helpers
import invariants
import reference_orbits
from orbitguard import atmosphere, constants, models
from orbitguard.api import propagate
from orbitguard.forces import drag

DRAG_ON = models.ForceModel(drag=True)


def _sma_m(states: np.ndarray) -> np.ndarray:
    """Большая полуось из энергии двухтельной задачи.

    Args:
        states: Состояния (N, 6), м и м/с.

    Returns:
        Большая полуось (N,), м.
    """
    energy = invariants.specific_energy_m2ps2(states,
                                              constants.MU_EARTH_M3_S2)
    return -constants.MU_EARTH_M3_S2 / (2 * energy)


def test_circular_decay_matches_analytic(monkeypatch):
    """При постоянной плотности da/dt совпадает с −ρ·B·√(μ·a)."""
    density_kgpm3 = 1e-10
    # Аналитическая формула не учитывает вращение атмосферы.
    monkeypatch.setattr(atmosphere, "density_kgpm3",
                        lambda altitude_m: density_kgpm3)
    monkeypatch.setattr(drag, "_EARTH_SPIN_RADPS", np.zeros(3))
    obj = force_helpers.satellite()
    period_s = reference_orbits.orbital_period_s(force_helpers.SMA_M)
    trajectory = propagate(obj, force_helpers.EPOCH, (0, 2 * period_s),
                           DRAG_ON)
    sma_m = _sma_m(trajectory.states)
    rate_mps = np.polyfit(trajectory.t_s, sma_m, 1)[0]
    expected = invariants.circular_decay_rate_mps(
        force_helpers.SMA_M, density_kgpm3, drag.ballistic_m2pkg(obj),
        constants.MU_EARTH_M3_S2,
    )
    assert rate_mps == pytest.approx(expected, rel=1e-3)


def test_corotating_object_has_no_drag():
    """Объект, движущийся вместе с атмосферой, не тормозится."""
    obj = force_helpers.satellite()
    r_m = np.array([4.0e6, -3.0e6, 4.5e6])
    v_mps = np.cross([0, 0, constants.OMEGA_EARTH_RADPS], r_m)
    accel = drag.accel_drag(0.0, r_m, v_mps,
                            force_helpers.context(obj, DRAG_ON))
    np.testing.assert_allclose(accel, 0.0, atol=1e-25)


def test_energy_decreases_monotonically():
    """Энергия орбиты монотонно убывает."""
    obj = force_helpers.satellite(constants.EARTH_RADIUS_M + 250_000.0)
    trajectory = propagate(obj, force_helpers.EPOCH, (0, 3_000.0), DRAG_ON)
    energy = invariants.specific_energy_m2ps2(trajectory.states,
                                              constants.MU_EARTH_M3_S2)
    assert np.all(np.diff(energy) < 0)


def test_leo_accel_order_of_magnitude():
    """На 400 км у CubeSat ускорение ~10⁻⁷–10⁻⁵ м/с², против скорости."""
    obj = force_helpers.satellite()
    r_m, v_mps = obj.state0[:3], obj.state0[3:]
    accel = drag.accel_drag(0.0, r_m, v_mps,
                            force_helpers.context(obj, DRAG_ON))
    assert 1e-7 < np.linalg.norm(accel) < 1e-5
    assert np.dot(accel, v_mps) < 0


def test_density_scale_scales_accel():
    """Множитель плотности линейно масштабирует ускорение."""
    obj = force_helpers.satellite()
    r_m, v_mps = obj.state0[:3], obj.state0[3:]
    base = drag.accel_drag(0.0, r_m, v_mps,
                           force_helpers.context(obj, DRAG_ON))
    scaled_forces = dataclasses.replace(DRAG_ON, density_scale=2.5)
    scaled = drag.accel_drag(0.0, r_m, v_mps,
                             force_helpers.context(obj, scaled_forces))
    np.testing.assert_allclose(scaled, 2.5 * base, rtol=1e-14)


@pytest.mark.parametrize("missing", ["mass_kg", "area_m2", "cd"])
def test_missing_mass_or_area_reported(missing):
    """Без массы, площади или cd расчёт с drag — ошибка ввода, не пропуск."""
    obj = force_helpers.satellite(**{missing: None})
    with pytest.raises(ValueError, match=missing):
        propagate(obj, force_helpers.EPOCH, (0, 10.0), DRAG_ON)
    # Без drag те же данные допустимы.
    propagate(obj, force_helpers.EPOCH, (0, 10.0), models.ForceModel())


def test_altitude_uses_ellipsoid():
    """Высота над эллипсоидом: на полюсе и экваторе разная при одном радиусе."""
    radius_m = constants.EARTH_RADIUS_M + 400_000.0
    polar_radius_m = constants.EARTH_RADIUS_M * (
        1 - constants.EARTH_FLATTENING)
    equator = atmosphere.geodetic_altitude_m(np.array([radius_m, 0, 0]))
    pole = atmosphere.geodetic_altitude_m(np.array([0, 0, radius_m]))
    assert equator == pytest.approx(400_000.0, abs=1e-6)
    assert pole == pytest.approx(radius_m - polar_radius_m, abs=1e-6)
    assert pole - equator == pytest.approx(21_385.0, abs=1.0)


def test_altitude_matches_closed_form_at_mid_latitude():
    """Точка, построенная из широты и высоты, даёт ту же высоту."""
    latitude_rad = np.radians(45.0)
    altitude_m = 400_000.0
    ecc_sq = constants.EARTH_FLATTENING * (2 - constants.EARTH_FLATTENING)
    normal_m = constants.EARTH_RADIUS_M / np.sqrt(
        1 - ecc_sq * np.sin(latitude_rad) ** 2)
    r_m = np.array([
        (normal_m + altitude_m) * np.cos(latitude_rad), 0.0,
        (normal_m * (1 - ecc_sq) + altitude_m) * np.sin(latitude_rad),
    ])
    assert atmosphere.geodetic_altitude_m(r_m) == pytest.approx(
        altitude_m, abs=1e-3)


def test_density_follows_table():
    """Плотность на границах слоёв совпадает с таблицей и убывает с высотой."""
    assert atmosphere.density_kgpm3(400_000.0) == pytest.approx(3.725e-12)
    assert atmosphere.density_kgpm3(1_200_000.0) < 3.019e-15
    heights_m = np.linspace(100_000.0, 1_000_000.0, 200)
    densities = [atmosphere.density_kgpm3(h) for h in heights_m]
    assert np.all(np.diff(densities) < 0)
