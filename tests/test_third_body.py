"""Притяжение Луны и Солнца, OG-15.

Эталон положений хранится в репозитории, без сети: геоцентрические
положения в GCRS (≈ ECI-J2000 с точностью ~0.02″), полученные
astropy 8.0.3 (get_body, эфемерида builtin) для дат UTC.
"""

import datetime

import numpy as np
import pytest

import force_helpers
from orbitguard import constants, ephemeris, models
from orbitguard.api import propagate
from orbitguard.forces import third_body

# Дата UTC, тело, положение в км.
REFERENCE_KM = (
    ("2000-01-01T12:00:00", "sun", (26486319.3, -132759545.5, -57557639.4)),
    ("2000-01-01T12:00:00", "moon", (-291540.4, -266734.6, -76111.5)),
    ("2006-04-02T00:00:00", "sun", (146236325.8, 28584350.4, 12392402.2)),
    ("2006-04-02T00:00:00", "moon", (187621.1, 286908.8, 155695.5)),
    ("2015-06-15T06:00:00", "sun", (16858505.3, 138557239.4, 60065997.7)),
    ("2015-06-15T06:00:00", "moon", (148544.0, 328742.2, 111235.0)),
    ("2026-12-01T00:00:00", "sun", (-54278273.2, -125867262.0, -54560560.0)),
    ("2026-12-01T00:00:00", "moon", (-341674.6, 147533.1, 56583.2)),
    ("2030-03-20T18:30:00", "sun", (148981046.7, -560481.7, -244414.9)),
    ("2030-03-20T18:30:00", "moon", (-352338.4, -67711.3, -60964.0)),
)
# Точность формул Montenbruck–Gill: угловые минуты, доли процента по
# расстоянию.
ANGLE_TOL_ARCMIN = {"sun": 1.5, "moon": 5.0}
DISTANCE_RTOL = {"sun": 1e-4, "moon": 2e-3}
POSITION = {"sun": ephemeris.sun_position_eci_m,
            "moon": ephemeris.moon_position_eci_m}


def _check_reference(body: str) -> None:
    """Сверяет положения тела со всеми эталонными датами.

    Args:
        body: sun или moon.
    """
    for date, name, expected_km in REFERENCE_KM:
        if name != body:
            continue
        epoch = datetime.datetime.fromisoformat(date).replace(
            tzinfo=datetime.timezone.utc)
        actual_m = POSITION[body](epoch, 0.0)
        expected_m = np.array(expected_km) * 1000
        cos_angle = np.dot(actual_m, expected_m) / (
            np.linalg.norm(actual_m) * np.linalg.norm(expected_m))
        angle_arcmin = np.degrees(np.arccos(min(cos_angle, 1.0))) * 60
        assert angle_arcmin < ANGLE_TOL_ARCMIN[body], date
        assert np.linalg.norm(actual_m) == pytest.approx(
            np.linalg.norm(expected_m), rel=DISTANCE_RTOL[body]), date


def test_sun_position_matches_reference():
    """Положение Солнца совпадает с опубликованным на нескольких датах."""
    _check_reference("sun")


def test_moon_position_matches_reference():
    """Положение Луны совпадает с опубликованным на нескольких датах."""
    _check_reference("moon")


def test_time_offset_moves_bodies_consistently():
    """t_s отсчитывается от эпохи: сдвиг эпохи и t_s дают одно положение."""
    later = force_helpers.EPOCH + datetime.timedelta(hours=5)
    for position in POSITION.values():
        np.testing.assert_allclose(
            position(force_helpers.EPOCH, 18_000.0), position(later, 0.0),
            rtol=1e-12)


@pytest.mark.parametrize("accel", [third_body.accel_moon,
                                   third_body.accel_sun])
def test_tidal_accel_zero_at_earth_center(accel):
    """Для точки в центре Земли ускорение равно нулю."""
    ctx = force_helpers.context(force_helpers.satellite(),
                                models.ForceModel(moon=True, sun=True))
    value = accel(0.0, np.zeros(3), np.zeros(3), ctx)
    np.testing.assert_allclose(value, 0.0, atol=1e-20)


@pytest.mark.parametrize("accel", [third_body.accel_moon,
                                   third_body.accel_sun])
def test_leo_accel_order_of_magnitude(accel):
    """На низкой орбите ускорение порядка 1e-7–1e-6 м/с²."""
    obj = force_helpers.satellite()
    ctx = force_helpers.context(obj, models.ForceModel(moon=True, sun=True))
    for t_s in np.linspace(0, 86_400, 7):
        value = accel(float(t_s), obj.state0[:3], obj.state0[3:], ctx)
        assert 1e-7 < np.linalg.norm(value) < 3e-6


def test_tidal_accel_matches_point_mass_limit():
    """Вдоль линии на тело возмущение ≈ 2·μ·r/d³ (приливное приближение)."""
    body_m = np.array([3.844e8, 0.0, 0.0])
    r_m = np.array([7.0e6, 0.0, 0.0])
    value = third_body.tidal_accel_mps2(r_m, body_m,
                                        constants.MU_MOON_M3_S2)
    expected = 2 * constants.MU_MOON_M3_S2 * 7.0e6 / 3.844e8**3
    assert value[0] == pytest.approx(expected, rel=0.05)


def test_disabled_bodies_have_no_effect():
    """Выключенные Луна и Солнце не влияют на результат, включённые — малы."""
    obj = force_helpers.satellite()
    span = (0, 5_400.0)
    base = propagate(obj, force_helpers.EPOCH, span, models.ForceModel())
    off = propagate(obj, force_helpers.EPOCH, span,
                    models.ForceModel(moon=False, sun=False))
    np.testing.assert_array_equal(base.states, off.states)
    on = propagate(obj, force_helpers.EPOCH, span,
                   models.ForceModel(moon=True, sun=True))
    shift_m = np.linalg.norm(on.states[-1, :3] - base.states[-1, :3])
    assert 0.1 < shift_m < 1_000.0
