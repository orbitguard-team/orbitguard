"""Тесты оценки Pc методом Монте-Карло (src/orbitguard/probability.py)."""

import dataclasses
import json
import math
import pathlib

import numpy as np
import pytest
from scipy import integrate, stats

from orbitguard import catalog, models, probability, scenarios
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


@pytest.mark.parametrize("radius, sigma_x, sigma_y, miss", [
    (20.0, 300.0, 300.0, (1200.0, 0.0)),
    (50.0, 100.0, 100.0, (0.0, 0.0)),
    (50.0, 100.0, 100.0, (300.0, 0.0)),
    (20.0, 10.0, 10.0, (30.0, 0.0)),
    (50.0, 300.0, 40.0, (120.0, 70.0)),
])
def test_hit_probability_matches_exact_integral(radius, sigma_x, sigma_y,
                                                miss):
    """Квадратура совпадает с двойным интегралом и при R ~ σ.

    Args:
        radius (float): Радиус круга, м.
        sigma_x (float): σ по первой оси, м.
        sigma_y (float): σ по второй оси, м.
        miss (tuple): Средний промах, м.
    """
    angle = 0.4
    turn = np.array([[math.cos(angle), -math.sin(angle)],
                     [math.sin(angle), math.cos(angle)]])
    covariance = turn @ np.diag([sigma_x**2, sigma_y**2]) @ turn.T
    center = turn @ np.asarray(miss)
    exact, _ = integrate.dblquad(
        lambda y, x: stats.norm.pdf(x, miss[0], sigma_x)
        * stats.norm.pdf(y, miss[1], sigma_y),
        -radius, radius, lambda x: -math.sqrt(radius**2 - x**2),
        lambda x: math.sqrt(radius**2 - x**2), epsabs=1e-14)
    chance = probability.hit_probability(center[None], covariance, radius)[0]
    assert chance == pytest.approx(exact, rel=1e-4)


def test_verdict_uses_estimate_error(pair):
    """Решение по порогу не зависит от зерна у границы.

    Args:
        pair (probability.Pair): Номинальная пара.
    """
    base = probability.Uncertainty(samples=50_000)
    risk = probability.monte_carlo([pair], base, 1000.0)
    sigmas = probability.PC_SIGMAS
    assert probability.verdict(risk, risk.pc * 2) == "pass"
    assert probability.verdict(risk, risk.pc / 2) == "fail"
    assert probability.verdict(risk, risk.pc + risk.pc_sigma) == "unclear"
    limit = risk.pc + sigmas * risk.pc_sigma * 0.5
    verdicts = {probability.verdict(probability.monte_carlo(
        [pair], dataclasses.replace(base, seed=seed), 1000.0), limit)
        for seed in range(4)}
    assert verdicts <= {"unclear", "fail"}
    assert "pass" not in verdicts


def test_object_stream_does_not_depend_on_other_pairs(pair):
    """Шум объекта зависит от его ключа, а не от набора пар.

    Args:
        pair (probability.Pair): Номинальная пара.
    """
    unc = probability.Uncertainty(samples=250_000, hard_body_m=100.0)
    other = dataclasses.replace(pair, key=7, name="Другой")
    alone = probability.monte_carlo([pair], unc, 1000.0)
    together = probability.monte_carlo([other, pair], unc, 1000.0)
    assert together.pairs[1].pc == alone.pairs[0].pc
    assert together.pairs[1].hits == alone.pairs[0].hits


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
    with pytest.raises(ValueError):
        probability.Uncertainty(samples=1.5e5)
    assert probability.Uncertainty(samples=np.int64(1000)).samples == 1000


@pytest.fixture(name="single_fragment_catalog")
def fixture_single_fragment_catalog(base: models.Scenario) -> catalog.Catalog:
    """Каталог с параметрами фрагмента из базового сценария.

    Args:
        base: Сценарий dangerous_feasible.

    Returns:
        Каталог с одним фрагментом.
    """
    debris = base.debris
    return catalog.Catalog(
        "test", base, np.arange(1), np.zeros(1, dtype=np.int8),
        np.array([debris.state0]),
        params=np.array([[debris.mass_kg, debris.area_m2, debris.cd]]),
    )


def test_assess_before_and_after_maneuver(single_fragment_catalog):
    """Манёвр-образец снижает риск столкновения и нарушения порога."""
    cat = single_fragment_catalog
    _, expected = scenarios.load_scenario_file(SCENARIO)
    assert expected is not None and expected.witness is not None
    witness = expected.witness.impulse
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


def test_assess_without_maneuver_reports_before_only(single_fragment_catalog):
    """Без манёвра есть только риск до манёвра."""
    cat = single_fragment_catalog
    late = models.Impulse(cat.base.limits.t_latest_s + 60.0, [0.0, 0.1, 0.0])
    result = catalog.select_maneuver(cat, candidates=[late])
    report = probability.assess(
        cat, result, probability.Uncertainty(samples=10_000))
    assert report.after is None
    assert report.before.violation > 0.5
