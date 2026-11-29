"""Тесты оценки Pc методом Монте-Карло (src/orbitguard/probability.py)."""

import dataclasses
import json
import math
import pathlib

import numpy as np
import pytest
from scipy import stats

from orbitguard import catalog, models, probability
from orbitguard.conjunction import find_closest_approach
from orbitguard.propagation import propagate

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "scenarios" / "dangerous_feasible.json"


@pytest.fixture(scope="module", name="base")
def fixture_base():
    """Сценарий dangerous_feasible.

    Returns:
        models.Scenario: Сценарий из файла.
    """
    return catalog.load_scenario(SCENARIO)


@pytest.fixture(scope="module", name="pair")
def fixture_pair(base):
    """Номинальная пара спутник–фрагмент со сближением 120 м.

    Args:
        base (models.Scenario): Сценарий.

    Returns:
        probability.Pair: Пара с точным TCA.
    """
    span = (0.0, base.horizon_s)
    sat = propagate(base.satellite, base.epoch, span, base.forces,
                    numerics=base.numerics)
    body = propagate(base.debris, base.epoch, span, base.forces,
                     numerics=base.numerics)
    closest = find_closest_approach(sat, body, base.safe_distance_m,
                                    (10_000.0, 11_600.0),
                                    numerics=base.numerics).closest
    return probability.Pair("Фрагмент", sat, (), body, closest)


def test_matches_rice_distribution(pair):
    """При σ на TCA промах в плоскости сближения распределён по Райсу."""
    sigma = 300.0
    unc = probability.Uncertainty((sigma,) * 3, (sigma,) * 3,
                                  velocity_mps=0.0, hard_body_m=20.0,
                                  samples=200_000)
    risk = probability.monte_carlo([pair], unc, 1000.0)
    scale = math.hypot(sigma, sigma)
    rice = stats.rice(pair.nominal.distance_m / scale, scale=scale)
    expected = rice.cdf(1000.0)
    assert risk.violation == pytest.approx(
        expected, abs=5 * math.sqrt(expected * (1 - expected) / unc.samples))
    expected = rice.cdf(20.0)
    # Условная оценка: разброс в разы меньше, чем у подсчёта попаданий.
    assert risk.pc == pytest.approx(expected, rel=0.03)
    assert risk.pc_sigma < 0.01 * expected
    assert risk.hits == pytest.approx(
        expected * unc.samples, abs=5 * math.sqrt(expected * unc.samples))
    assert risk.pairs[0].pc == pytest.approx(risk.pc)
    assert len(risk.miss_m) == probability.HISTOGRAM_SAMPLES


def test_same_seed_reproducible(pair):
    """Одинаковое зерно — одинаковый результат."""
    unc = probability.Uncertainty(samples=30_000, hard_body_m=100.0)
    first = probability.monte_carlo([pair], unc, 1000.0)
    second = probability.monte_carlo([pair], unc, 1000.0)
    assert first.pc == second.pc and first.violation == second.violation
    np.testing.assert_array_equal(first.miss_m, second.miss_m)


def test_chunks_do_not_change_counts(pair, monkeypatch):
    """Разбиение на чанки не теряет испытаний."""
    unc = probability.Uncertainty(samples=25_001, hard_body_m=100.0)
    monkeypatch.setattr(probability, "SAMPLE_CHUNK", 10_000)
    risk = probability.monte_carlo([pair], unc, 1000.0)
    assert risk.samples == 25_001
    assert risk.violation * risk.samples == pytest.approx(
        round(risk.violation * risk.samples))


def test_transition_matches_nonlinear_kepler(pair):
    """Линейный перенос совпадает с разностью точных решений Кеплера."""
    state = pair.satellite.state_at(0.0)
    deviation = np.array([[300.0, -200.0, 100.0, 0.1, -0.2, 0.05]])
    moved = catalog.kepler_states(np.vstack((state, state + deviation)),
                                  np.array([10_800.0]))[:, 0]
    exact = moved[1] - moved[0]
    linear = probability.carry(pair.satellite, (), 10_800.0) @ deviation[0]
    assert np.linalg.norm(linear[:3] - exact[:3]) < 1e-3 * np.linalg.norm(
        exact[:3])


def test_epoch_errors_grow_along_track(pair):
    """Ошибка с эпохи растёт: риск нарушения меньше, чем при σ на TCA."""
    at_tca = probability.Uncertainty(samples=20_000)
    at_epoch = dataclasses.replace(at_tca, at_epoch=True)
    near = probability.monte_carlo([pair], at_tca, 1000.0)
    spread = probability.monte_carlo([pair], at_epoch, 1000.0)
    assert spread.violation < near.violation
    assert np.median(spread.miss_m) > np.median(near.miss_m)


def test_hit_probability_small_circle():
    """Малый круг в центре: πR² · плотность ≈ 1 − exp(−R² / 2σ²)."""
    sigma, radius = 100.0, 5.0
    chance = probability.hit_probability(
        np.zeros((1, 2)), np.eye(2) * sigma**2, radius)[0]
    exact = -math.expm1(-radius**2 / (2 * sigma**2))
    assert chance == pytest.approx(exact, rel=1e-3)
    far = probability.hit_probability(np.array([[3 * sigma, 0.0]]),
                                      np.eye(2) * sigma**2, radius)[0]
    assert far == pytest.approx(chance * math.exp(-4.5))


def test_uncertainty_validation():
    """Неверные σ и параметры испытаний отвергаются."""
    with pytest.raises(ValueError):
        probability.Uncertainty(satellite_rtn_m=(1.0, 2.0))
    with pytest.raises(ValueError):
        probability.Uncertainty(object_rtn_m=(1.0, -1.0, 1.0))
    with pytest.raises(ValueError):
        probability.Uncertainty(object_rtn_m=(0.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        probability.Uncertainty(hard_body_m=0.0)
    with pytest.raises(ValueError):
        probability.Uncertainty(samples=0)


def test_assess_before_and_after_maneuver(base):
    """Манёвр-образец снижает Pc ниже порога CARA."""
    cat = catalog.Catalog("test", base, np.arange(1),
                          np.zeros(1, dtype=np.int8),
                          np.array([base.debris.state0]))
    witness = models.Impulse(0.0, [0.03776693780730664, -0.09115491238193761,
                                   0.0162616222222848])
    result = catalog.select_maneuver(cat, candidates=[witness])
    assert result.status is models.Status.FEASIBLE
    report = probability.assess(
        cat, result, probability.Uncertainty(samples=100_000))
    assert report.before.pc > probability.CARA_PC_LIMIT
    assert report.after.pc < probability.CARA_PC_LIMIT
    assert report.after.violation < report.before.violation
    assert report.alternative is None and report.tried == 0
    assert report.before.pairs[0].nominal.distance_m == pytest.approx(
        120.0, abs=1.0)
    assert report.after.pairs[0].nominal.distance_m > 1000.0
    payload = json.dumps(probability.to_dict(report), allow_nan=False)
    assert '"pc_limit"' in payload


def test_assess_without_maneuver_reports_before_only(base):
    """Без манёвра есть только риск до манёвра."""
    cat = catalog.Catalog("test", base, np.arange(1),
                          np.zeros(1, dtype=np.int8),
                          np.array([base.debris.state0]))
    late = models.Impulse(base.limits.t_latest_s + 60.0, [0.0, 0.1, 0.0])
    result = catalog.select_maneuver(cat, candidates=[late])
    report = probability.assess(
        cat, result, probability.Uncertainty(samples=10_000))
    assert report.after is None
    assert report.before.violation > 0.5
