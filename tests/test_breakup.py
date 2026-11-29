"""Проверки упрощённой модели разрушения NASA SBM."""

import numpy as np
import pytest

from orbitguard import breakup
from orbitguard.constants import EARTH_RADIUS_M, MU_EARTH_M3_S2

IRIDIUM = breakup.Event("collision", 560.0, 900.0, 11_700.0)


def _circular(altitude_m: float, phase_rad: float = 0.0) -> np.ndarray:
    """Круговая экваториальная орбита.

    Args:
        altitude_m: Высота, м.
        phase_rad: Аргумент широты, рад.

    Returns:
        Состояние (6,), м и м/с.
    """
    radius = EARTH_RADIUS_M + altitude_m
    speed = np.sqrt(MU_EARTH_M3_S2 / radius)
    return np.array([radius * np.cos(phase_rad), radius * np.sin(phase_rad),
                     0.0, -speed * np.sin(phase_rad),
                     speed * np.cos(phase_rad), 0.0])


def test_catastrophic_threshold_40_j_per_g():
    """Порог 40 Дж/г разделяет полное и частичное разрушение."""
    speed = np.sqrt(2 * 40_000.0 * 1000.0 / 1.0)
    assert breakup.is_catastrophic(
        breakup.Event("collision", 1000.0, 1.0, speed * 1.01))
    assert not breakup.is_catastrophic(
        breakup.Event("collision", 1000.0, 1.0, speed * 0.99))


def test_cumulative_count_formulas():
    """Степенные законы столкновения и взрыва из Johnson et al. 2001."""
    expected = 0.1 * 1460.0**0.75 * 0.1**-1.71
    assert breakup.cumulative_count(IRIDIUM, 0.1) == pytest.approx(expected)
    small = breakup.Event("collision", 1000.0, 1.0, 1000.0)
    assert breakup.cumulative_count(small, 1.0) == pytest.approx(0.1)
    blast = breakup.Event("explosion", 1000.0, scale=2.0)
    assert breakup.cumulative_count(blast, 1.0) == pytest.approx(12.0)


def test_sampled_sizes_follow_power_law():
    """Число и распределение Lc совпадают со степенным законом."""
    fragments = breakup.sample_fragments(IRIDIUM, np.random.default_rng(1))
    lc_m = fragments.lc_m
    expected = (breakup.cumulative_count(IRIDIUM, 0.1)
                - breakup.cumulative_count(IRIDIUM, 1.0))
    assert len(lc_m) == round(float(expected))
    assert lc_m.min() >= 0.1 and lc_m.max() <= 1.0
    share = np.mean(lc_m >= 0.2)
    theory = ((breakup.cumulative_count(IRIDIUM, 0.2)
               - breakup.cumulative_count(IRIDIUM, 1.0)) / expected)
    assert share == pytest.approx(theory, abs=0.03)


def test_area_to_mass_modes():
    """Среднее log10(A/m) совпадает с параметрами распределений."""
    rng = np.random.default_rng(2)
    small = np.log10(breakup.area_to_mass(np.full(20_000, 0.01), rng))
    # χ = −2: малые фрагменты, μ = −0.3.
    assert small.mean() == pytest.approx(-0.3, abs=0.02)
    large = np.log10(breakup.area_to_mass(np.full(20_000, 1.0), rng))
    # χ = 0: α = 0.3 + 0.4·1.2 = 0.78, μ1 = −0.95, μ2 = −2.0.
    assert large.mean() == pytest.approx(
        0.78 * -0.95 + 0.22 * -2.0, abs=0.02)
    body = np.log10(breakup.area_to_mass(np.full(20_000, 1.0), rng, True))
    assert body.mean() == pytest.approx(0.5 * -0.9 + 0.5 * -0.9, abs=0.02)


def test_delta_v_lognormal_and_isotropic():
    """Δv логнормален по A/m, направления без выделенной оси."""
    event = breakup.Event("collision", 1e5, 1e5, 10_000.0, lc_min_m=0.05)
    fragments = breakup.sample_fragments(event, np.random.default_rng(3))
    speed = np.linalg.norm(fragments.dv_mps, axis=1)
    residual = np.log10(speed) - (0.9 * np.log10(fragments.am_m2_kg) + 2.9)
    assert residual.mean() == pytest.approx(0.0, abs=0.01)
    assert residual.std() == pytest.approx(0.4, abs=0.01)
    unit = fragments.dv_mps / speed[:, None]
    np.testing.assert_allclose(unit.mean(axis=0), 0.0, atol=0.02)


def test_explosion_slower_than_collision():
    """Взрыв разбрасывает фрагменты медленнее столкновения."""
    rng = np.random.default_rng(4)
    blast = breakup.sample_fragments(
        breakup.Event("explosion", 1000.0, lc_min_m=0.05), rng)
    hit = breakup.sample_fragments(IRIDIUM, rng)
    assert (np.median(np.linalg.norm(blast.dv_mps, axis=1))
            < np.median(np.linalg.norm(hit.dv_mps, axis=1)))


def test_mass_from_area_and_reproducibility():
    """Масса равна A/(A/m); одно зерно даёт одно облако."""
    first = breakup.sample_fragments(IRIDIUM, np.random.default_rng(5))
    again = breakup.sample_fragments(IRIDIUM, np.random.default_rng(5))
    np.testing.assert_allclose(first.mass_kg * first.am_m2_kg, first.area_m2)
    np.testing.assert_array_equal(first.dv_mps, again.dv_mps)
    part = first.select(first.lc_m > 0.5)
    assert len(part.mass_kg) == np.count_nonzero(first.lc_m > 0.5)


def test_cloud_states_and_on_orbit():
    """Фрагменты стартуют из точки разрушения; сход с орбиты отсеян."""
    parent = _circular(700e3)
    fragments = breakup.Fragments(
        np.ones(3), np.ones(3), np.ones(3), np.ones(3),
        np.array([[0.0, 10.0, 0.0], [0.0, 5000.0, 0.0],
                  [0.0, -2000.0, 0.0]]))
    states = breakup.cloud_states(parent, fragments)
    np.testing.assert_array_equal(states[:, :3], np.tile(parent[:3], (3, 1)))
    np.testing.assert_allclose(states[0, 3:], parent[3:] + [0, 10, 0])
    np.testing.assert_array_equal(breakup.on_orbit(states),
                                  [True, False, False])


def test_first_encounters_counts_pairs_once():
    """Пара на одной орбите со сдвигом ближе радиуса, далёкая — нет."""
    times = np.arange(0.0, 600.0, 60.0)
    a, b = _circular(700e3), _circular(700e3, 1e-4)
    far = _circular(700e3, np.pi)
    moments = breakup.first_encounters(np.array([a, b, far]), None, times,
                                       5_000.0)
    np.testing.assert_array_equal(moments, [0.0])
    moments = breakup.first_encounters(np.array([a]), np.array([b, far]),
                                       times, 5_000.0)
    np.testing.assert_array_equal(moments, [0.0])


def test_first_encounter_between_nodes():
    """Вход в радиус между узлами получает момент входа, а не узла."""
    times = np.arange(0.0, 300.0, 60.0)
    speed = 100.0
    # Прямолинейное сближение: 2 км по оси y, далеко по оси x.
    base = _circular(700e3)
    other = base.copy()
    other[1] += 2_000.0
    other[0] += speed * 70.0
    other[3] -= speed
    # Ближе 5 км: |(7000 − 100t, 2000)| < 5000 ⇒ t > 70 − √21·10 ≈ 24.2 с.
    moment = breakup.first_encounters(np.array([base]), np.array([other]),
                                      times, 5_000.0)
    assert moment.shape == (1,)
    assert moment[0] == pytest.approx(70.0 - np.sqrt(21.0) * 10.0, abs=1.0)


@pytest.mark.parametrize(("distance_m", "speed_mps", "expected"), [
    (5100.0, 100.0, []),
    (11100.0, -100.0, []),
    (4900.0, 100.0, [0.0]),
    (10900.0, -100.0, [59.0]),
])
def test_first_encounter_respects_horizon(
    monkeypatch, distance_m, speed_mps, expected,
):
    """Крайние полушаги не считают вход до начала и после конца."""
    def linear_tracks(states: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Прямолинейное движение без погрешности пропагатора.

        Args:
            states: Начальные состояния.
            times: Сетка времени, с.

        Returns:
            Состояния с постоянной скоростью в моменты сетки.
        """
        tracks = np.repeat(states[:, None, :], len(times), axis=1)
        tracks[..., :3] += times[None, :, None] * tracks[..., 3:]
        return tracks

    monkeypatch.setattr(breakup, "kepler_states", linear_tracks)
    reference = np.zeros((1, 6))
    fragment = np.array([[distance_m, 0.0, 0.0, speed_mps, 0.0, 0.0]])
    moments = breakup.first_encounters(
        fragment, reference, np.array([0.0, 60.0]), 5000.0,
    )
    np.testing.assert_allclose(moments, expected)
