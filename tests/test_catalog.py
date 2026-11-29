"""Тесты прототипа скрининга каталога (src/orbitguard/catalog.py)."""

import dataclasses
import json
import math
import os
import pathlib
import sqlite3
import sys

import numpy as np
import pytest

from orbitguard import catalog, models
from orbitguard.constants import EARTH_RADIUS_M, MU_EARTH_M3_S2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# pylint: disable=wrong-import-position,wrong-import-order
import twobody_reference as ref  # noqa: E402

DEMO = ROOT / "catalogs" / "demo"


def _circular(altitude_m: float, inclination_rad: float = 0.9,
              phase_rad: float = 0.0) -> np.ndarray:
    """Состояние круговой орбиты (6,).

    Args:
        altitude_m: Высота над сферой, м.
        inclination_rad: Наклонение, рад.
        phase_rad: Аргумент широты, рад.

    Returns:
        Состояние ECI, м и м/с.
    """
    return ref.elements_to_state(EARTH_RADIUS_M + altitude_m, 0.0,
                                 inclination_rad, 0.3, 0.0, phase_rad)


def test_altitude_bands_circular_elliptic_open():
    """Перигей и апогей совпадают с заданными; незамкнутая орбита — NaN."""
    rp, ra = EARTH_RADIUS_M + 400e3, EARTH_RADIUS_M + 1_200e3
    sma, ecc = (rp + ra) / 2, (ra - rp) / (ra + rp)
    elliptic = ref.elements_to_state(sma, ecc, 1.0, 0.2, 0.4, 2.0)
    escape = _circular(500e3).copy()
    escape[3:] *= 1.5
    bands = catalog.altitude_bands_m(
        np.array([_circular(500e3), elliptic, escape]))
    np.testing.assert_allclose(bands[0], [500e3, 500e3], atol=1e-3)
    np.testing.assert_allclose(bands[1], [400e3, 1_200e3], atol=1e-3)
    assert np.isnan(bands[2]).all()


def test_kepler_matches_reference_universal_variables():
    """Векторный Кеплер совпадает с эталоном tools/twobody_reference."""
    rp, ra = EARTH_RADIUS_M + 300e3, EARTH_RADIUS_M + 35_786e3
    gto = ref.elements_to_state((rp + ra) / 2, (ra - rp) / (ra + rp),
                                0.12, 1.0, 2.0, 0.5)
    states = np.array([_circular(420e3), _circular(35_786e3, 0.0), gto])
    times = np.array([0.0, 1_000.0, 14_400.0, 86_400.0])
    got = catalog.kepler_states(states, times)
    for i, state in enumerate(states):
        for j, time in enumerate(times):
            expected = ref.kepler(state, time)[0]
            np.testing.assert_allclose(got[i, j, :3], expected[:3], atol=1e-2)
            np.testing.assert_allclose(got[i, j, 3:], expected[3:], atol=1e-5)


def test_kepler_conserves_energy():
    """Удельная энергия постоянна вдоль аналитической траектории."""
    states = catalog.kepler_states(np.array([_circular(700e3)]),
                                   np.linspace(0, 20_000, 50))[0]
    energy = (np.sum(states[:, 3:]**2, axis=1) / 2
              - MU_EARTH_M3_S2 / np.linalg.norm(states[:, :3], axis=1))
    assert np.ptp(energy) < 1e-6 * abs(energy[0])


def test_linear_minima_finds_miss_between_nodes():
    """Прямолинейный пролёт с промахом 250 м посередине между узлами."""
    times = np.arange(0.0, 601.0, 60.0)
    speed, miss, tca = 10_000.0, 250.0, 330.0
    relative = np.zeros((times.size, 6))
    relative[:, 0] = speed * (times - tca)
    relative[:, 1] = miss
    relative[:, 3] = speed
    assert catalog.linear_minima(relative, 60.0) == pytest.approx(miss)


def _catalog(states: np.ndarray, base: models.Scenario) -> catalog.Catalog:
    """Каталог фрагментов: 0.4 кг, 0.03 м², Cd 2.2 (нужны для drag).

    Args:
        states: (N, 6) состояния.
        base: Базовый сценарий.

    Returns:
        Каталог.
    """
    count = len(states)
    return catalog.Catalog("test", base, np.arange(count),
                           np.zeros(count, dtype=np.int8), states,
                           np.tile([0.4, 0.03, 2.2], (count, 1)))


def test_screen_filters_by_altitude_and_flags_close(dangerous_base):
    """Далёкие по высоте объекты отсеяны, близкий — помечен."""
    sat = dangerous_base.satellite.state0
    close = sat.copy()
    close[:3] += sat[:3] / np.linalg.norm(sat[:3]) * 200.0
    states = np.array([close, _circular(20_000e3), _circular(1_500e3)])
    times = np.linspace(0.0, 3_600.0, 61)
    track = catalog.kepler_states(sat[None], times)
    flagged, stats, _ = catalog.screen(_catalog(states, dangerous_base), track,
                                    times, 6_000.0, chunk=2)
    assert stats.total == 3
    assert stats.after_altitude == 1
    assert list(flagged[0]) == [0]
    assert flagged[0][0] <= 200.0 + 1e-6


def test_catalog_rejects_bad_shapes(dangerous_base):
    """Несовпадающие размеры массивов отвергаются."""
    with pytest.raises(ValueError):
        catalog.Catalog("x", dangerous_base, np.arange(2),
                        np.zeros(2, dtype=np.int8), np.zeros((3, 6)))
    with pytest.raises(ValueError):
        catalog.Catalog("x", dangerous_base, np.arange(0),
                        np.zeros(0, dtype=np.int8), np.zeros((0, 6)))


def test_save_load_roundtrip(tmp_path, dangerous_base):
    """Каталог сохраняется в .npy и читается через mmap без потерь."""
    states = np.array([_circular(420e3), _circular(800e3, phase_rad=1.0)])
    catalog.save_catalog(
        tmp_path, name="rt", base_scenario=str(
            ROOT / "scenarios" / "dangerous_feasible.json"),
        ids=np.array([7, 8]), kinds=np.array([0, 2]), states=states,
        params=np.array([[1.0, 0.1, 2.2], [2.0, 0.2, 2.2]]),
        names={7: "семь"})
    loaded = catalog.load_catalog(tmp_path)
    assert isinstance(loaded.states, np.memmap)
    np.testing.assert_array_equal(loaded.states, states)
    assert loaded.label(0) == "семь"
    assert loaded.label(1) == "Объект 8"
    assert loaded.kind(1) == "rocket_body"
    assert loaded.body(1).mass_kg == 2.0
    assert loaded.base.name == dangerous_base.name


def test_sqlite_catalog_roundtrip(tmp_path, dangerous_base):
    """SQLite сохраняет единицы, имена, типы, параметры и сценарий."""
    states = np.array([_circular(420e3), _circular(800e3, phase_rad=1.0)])
    original = catalog.Catalog(
        "sqlite-rt", dangerous_base, np.array([7, 8]),
        np.array([0, 2]), states,
        np.array([[1.0, 0.1, 2.2], [2.0, 0.2, 2.2]]), {7: "семь"},
        "синтетические тестовые данные")
    path = tmp_path / "catalog.sqlite3"
    scenario = ROOT / "scenarios" / "dangerous_feasible.json"
    catalog.save_catalog_sqlite(
        path, original, base_scenario=os.path.relpath(scenario, tmp_path))
    loaded = catalog.load_catalog_sqlite(path)
    np.testing.assert_array_equal(loaded.ids, original.ids)
    np.testing.assert_array_equal(loaded.kinds, original.kinds)
    np.testing.assert_array_equal(loaded.states, original.states)
    np.testing.assert_array_equal(loaded.params, original.params)
    assert loaded.label(0) == "семь"
    assert loaded.kind(1) == "rocket_body"
    assert loaded.source == original.source
    assert loaded.base.name == dangerous_base.name


def test_sqlite_catalog_failed_replacement_preserves_existing(
    tmp_path, dangerous_base,
):
    """Ошибка вставки откатывает замену старых таблиц и метаданных."""
    states = np.array([_circular(420e3), _circular(800e3)])
    original = catalog.Catalog(
        "original", dangerous_base, np.array([7, 8]), np.array([0, 0]),
        states, names={7: "семь"}, source="original source",
    )
    path = tmp_path / "catalog.sqlite3"
    scenario = os.path.relpath(
        ROOT / "scenarios" / "dangerous_feasible.json", tmp_path,
    )
    catalog.save_catalog_sqlite(path, original, base_scenario=scenario)
    invalid = dataclasses.replace(
        original, ids=np.array([9, 9]), name="replacement",
        states=states * 1.01,
    )

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        catalog.save_catalog_sqlite(path, invalid, base_scenario=scenario)

    loaded = catalog.load_catalog_sqlite(path)
    np.testing.assert_array_equal(loaded.ids, original.ids)
    np.testing.assert_array_equal(loaded.states, original.states)
    assert loaded.name == original.name
    assert loaded.source == original.source
    assert loaded.label(0) == original.label(0)


def test_sqlite_catalog_rejects_empty_and_unknown_version(tmp_path):
    """Пустая база и неизвестная версия схемы дают понятную ошибку."""
    empty = tmp_path / "empty.sqlite3"
    sqlite3.connect(empty).close()
    with pytest.raises(ValueError, match="Версия SQLite-каталога"):
        catalog.load_catalog_sqlite(empty)

    wrong_version = tmp_path / "wrong-version.sqlite3"
    with sqlite3.connect(wrong_version) as connection:
        connection.execute("PRAGMA user_version = 2")
    with pytest.raises(ValueError, match="Версия SQLite-каталога 2"):
        catalog.load_catalog_sqlite(wrong_version)


def test_rtn_components_of_grid(dangerous_base):
    """Сетка кандидатов содержит только ±T с заданными модулями."""
    nominal = catalog.propagate(
        dangerous_base.satellite, dangerous_base.epoch,
        (0.0, dangerous_base.horizon_s), dangerous_base.forces)
    grid = catalog.grid_candidates(nominal, dangerous_base.limits)
    assert len(grid) == (catalog.TIME_SAMPLES * len(catalog.DIRECTIONS_RTN)
                         * len(catalog.BUDGET_FRACTIONS))
    for impulse in grid:
        radial, along, normal = catalog.rtn_components(nominal, impulse)
        assert abs(radial) < 1e-9 and abs(normal) < 1e-9
        assert math.isclose(abs(along), impulse.dv_mps, rel_tol=1e-12)


@pytest.fixture(scope="module", name="demo_result")
def fixture_demo_result():
    """Результат выбора манёвра на демонстрационном каталоге.

    Returns:
        tuple: Каталог и результат select_maneuver.
    """
    cat = catalog.load_catalog(DEMO)
    return cat, catalog.select_maneuver(cat)


def test_demo_rejects_naive_maneuver(demo_result):
    """Учёт соседей отвергает самый дешёвый манёвр против угрозы."""
    cat, result = demo_result
    assert result.status is models.Status.FEASIBLE
    assert result.best is not result.naive
    assert result.threats == ("Фрагмент i=82.6° №1 (главная угроза)",)
    naive = next(c for c in result.checks if c.impulse is result.naive)
    assert not naive.admissible
    assert naive.reason == "Новое сближение с соседом"
    assert "ловушка" in naive.worst_name
    safe = cat.base.safe_distance_m
    for row in result.rows:
        assert row.after is None or row.after.distance_m > safe
    report = json.loads(json.dumps(catalog.report(cat, result),
                                   allow_nan=False))
    assert report["status"] == "feasible"
    assert report["screening"]["total"] == len(cat.ids)


def test_demo_best_is_cheapest_admissible(demo_result):
    """Выбран минимальный Δv среди допустимых кандидатов."""
    _, result = demo_result
    admissible = [c.impulse.dv_mps for c in result.checks if c.admissible]
    assert result.best.dv_mps == pytest.approx(min(admissible), abs=1e-9)


def test_already_safe_without_threats(dangerous_base):
    """Без опасных объектов статус already_safe и пустой журнал."""
    states = np.array([_circular(1_000e3), _circular(600e3, 1.5, 2.0)])
    result = catalog.select_maneuver(_catalog(states, dangerous_base))
    assert result.status is models.Status.ALREADY_SAFE
    assert result.best is None and not result.checks


def test_out_of_window_candidate_rejected(dangerous_base):
    """Кандидат вне окна отвергается с причиной, без расчёта."""
    cat = _catalog(np.array([dangerous_base.debris.state0]), dangerous_base)
    late = models.Impulse(dangerous_base.limits.t_latest_s + 60.0,
                          [0.0, 0.1, 0.0])
    result = catalog.select_maneuver(cat, candidates=[late])
    assert result.status is models.Status.NO_FEASIBLE_CANDIDATE
    assert result.checks[0].reason == "Время импульса вне окна манёвра"


@pytest.fixture(name="dangerous_base")
def fixture_dangerous_base():
    """Базовый сценарий dangerous_feasible.

    Returns:
        models.Scenario: Сценарий из файла.
    """
    return catalog.load_scenario(ROOT / "scenarios" / "dangerous_feasible.json")


def test_dataclass_is_frozen(dangerous_base):
    """Каталог неизменяем."""
    cat = _catalog(np.array([_circular(500e3)]), dangerous_base)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cat.name = "y"  # type: ignore[misc]


def test_screen_band_covers_post_impulse_samples(dangerous_base):
    """Фильтр высот учитывает узлы после импульса, а не только t = 0."""
    times = np.linspace(0.0, 1_800.0, 31)
    high = _circular(800e3, 1.2)
    track = catalog.kepler_states(high[None], times)
    track[:, :15] = catalog.kepler_states(_circular(420e3)[None],
                                          times[:15])
    flagged, stats, _ = catalog.screen(_catalog(high[None], dangerous_base),
                                    track, times, 6_000.0)
    assert stats.after_altitude == 1
    assert 0 in flagged[0]


def _crossing(state: np.ndarray, t_s: float) -> np.ndarray:
    """Круговая орбита через положение state в t_s в другой плоскости.

    Args:
        state: Состояние спутника в момент t_s (6,).
        t_s: Момент сближения, с.

    Returns:
        Состояние соседа на t = 0 (6,).
    """
    position = state[:3]
    radius = float(np.linalg.norm(position))
    radial = position / radius
    normal = np.cross(position, state[3:])
    normal /= np.linalg.norm(normal)
    along = np.cross(normal, radial)
    speed = math.sqrt(MU_EARTH_M3_S2 / radius)
    velocity = speed * (math.cos(0.6) * along + math.sin(0.6) * normal)
    return ref.kepler(np.concatenate((position, velocity)), -t_s)[0]


def test_late_impulse_new_conjunction_rejected(dangerous_base):
    """Регрессия из ревью #39: импульс в t = 120 с поднимает орбиту.

    Сосед на поднятой орбите не должен отсеиваться фильтром высот,
    и кандидат с новым сближением должен быть отвергнут.
    """
    sat0 = ref.elements_to_state(7_000e3, 0.0, 0.9, 0.3, 0.0, 0.0)
    # Геометрия задана в центральном поле (_crossing — Кеплер).
    base = dataclasses.replace(
        dangerous_base, horizon_s=3_300.0,
        satellite=models.SpaceObject("sat", sat0),
        limits=models.ManeuverLimits(50.0, 0.0, 3_000.0),
        forces=models.ForceModel())
    span = (0.0, base.horizon_s)
    nominal = catalog.propagate(base.satellite, base.epoch, span, base.forces)
    burn_state = nominal.state_at(120.0, side="left")
    along = burn_state[3:] / np.linalg.norm(burn_state[3:])
    impulse = models.Impulse(120.0, 30.0 * along)
    after = catalog.propagate(base.satellite, base.epoch, span, base.forces,
                              impulses=(impulse,))
    threat = _crossing(nominal.state_at(1_800.0), 1_800.0)
    trap = _crossing(after.state_at(3_060.0), 3_060.0)
    assert catalog.altitude_bands_m(trap[None])[0, 0] > (
        catalog.altitude_bands_m(sat0[None])[0, 1] + 50e3)
    result = catalog.select_maneuver(
        _catalog(np.array([threat, trap]), base), candidates=[impulse])
    assert result.threats == ("Объект 0",)
    assert result.status is models.Status.NO_FEASIBLE_CANDIDATE
    check = result.checks[0]
    assert check.worst_name == "Объект 1"
    assert check.reason == "Новое сближение с соседом"


def test_open_orbit_goes_to_precise_check(dangerous_base):
    """Регрессия из ревью #39: незамкнутая орбита не даёт already_safe."""
    sat = dangerous_base.satellite.state0
    radial = sat[:3] / np.linalg.norm(sat[:3])
    position = sat[:3] + 100.0 * radial
    along = sat[3:] - (sat[3:] @ radial) * radial
    along /= np.linalg.norm(along)
    escape = math.sqrt(2 * MU_EARTH_M3_S2 / np.linalg.norm(position))
    state = np.concatenate((position, (escape + 30.0) * along))
    result = catalog.select_maneuver(_catalog(state[None], dangerous_base),
                                     candidates=[])
    assert result.stats.open_orbits == 1
    assert result.status is models.Status.NO_FEASIBLE_CANDIDATE
    assert result.threats == ("Объект 0",)
    assert result.rows[0].before.distance_m < dangerous_base.safe_distance_m
    cat = _catalog(state[None], dangerous_base)
    exported = json.loads(json.dumps(catalog.report(cat, result),
                                     allow_nan=False))
    assert exported["neighbors"][0]["band_km"] == [None, None]


def test_candidate_after_horizon_rejected(dangerous_base):
    """Регрессия из ревью #39: импульс после горизонта не роняет расчёт."""
    cat = _catalog(np.array([dangerous_base.debris.state0]), dangerous_base)
    late = models.Impulse(dangerous_base.horizon_s + 1.0, [0.0, 0.1, 0.0])
    result = catalog.select_maneuver(cat, candidates=[late])
    check = result.checks[0]
    assert check.reason == "Время импульса вне окна манёвра"
    assert check.rtn_mps is None
    assert catalog.report(cat, result)["candidates"][0]["rtn_mps"] is None


def test_two_stage_times_cover_window():
    """Грубая сетка начинается в начале окна и включает его конец."""
    limits = models.ManeuverLimits(0.5, 100.0, 2_000.0)
    times = catalog.two_stage_times(limits, 900.0)
    assert times == [100.0, 1_000.0, 1_900.0, 2_000.0]


def test_refine_candidates_around_spot(dangerous_base):
    """Уточнение: шаг 1 мин в ±полшага, то же направление, Δv рядом."""
    nominal = catalog.propagate(
        dangerous_base.satellite, dangerous_base.epoch,
        (0.0, dangerous_base.horizon_s), dangerous_base.forces)
    limits = dangerous_base.limits
    impulse = catalog.build_rtn_candidates(
        nominal, times_s=[4_500.0], magnitudes_mps=[0.25],
        directions_rtn=[np.array([0.0, -1.0, 0.0])])[0]
    spot = catalog.CandidateCheck(
        impulse, True, catalog.rtn_components(nominal, impulse))
    for cheaper, other in ((True, 0.2), (False, 0.3)):
        found = catalog.refine_candidates(nominal, limits, [spot],
                                          cheaper=cheaper)
        half = catalog.COARSE_STEP_S / 2
        times = sorted({round(i.t_s) for i in found})
        assert times[0] == 4_500 - half and times[-1] == 4_500 + half
        assert np.allclose(np.diff(times), catalog.FINE_STEP_S)
        dvs = sorted({round(i.dv_mps, 6) for i in found})
        assert dvs == sorted([0.25, other])
        for item in found:
            assert catalog.rtn_components(nominal, item)[1] < 0


def test_demo_two_stage_search(demo_result):
    """Оба этапа есть в журнале; уточнение не хуже грубой сетки."""
    _, result = demo_result
    stages = {c.stage for c in result.checks}
    assert stages == {"грубая сетка", "уточнение"}

    def best(stage):
        """Лучший допустимый кандидат этапа.

        Args:
            stage (str): Название этапа.

        Returns:
            catalog.CandidateCheck: Минимальный Δv, затем больший запас.
        """
        ok = [c for c in result.checks if c.stage == stage and c.admissible]
        return min(ok, key=lambda c: (round(c.impulse.dv_mps, 9),
                                      -_margin(c)))

    coarse, fine = best("грубая сетка"), best("уточнение")
    chosen = next(c for c in result.checks if c.impulse is result.best)
    assert chosen.admissible
    assert round(chosen.impulse.dv_mps, 9) <= round(coarse.impulse.dv_mps, 9)
    if round(fine.impulse.dv_mps, 9) == round(coarse.impulse.dv_mps, 9):
        assert _margin(chosen) >= _margin(coarse)


def _margin(check: catalog.CandidateCheck) -> float:
    """Дистанция до ближайшего объекта; без соседей — бесконечность.

    Args:
        check: Проверенный кандидат.

    Returns:
        Дистанция, м.
    """
    return check.worst.distance_m if check.worst else math.inf


def test_refinement_rescues_when_coarse_grid_has_no_safe_option(
        dangerous_base):
    """Сквозной случай: на грубой сетке безопасных нет, уточнение находит.

    Центральное поле, круговая орбита, окно 1000–1800 с и Δv_max = 10 м/с:
    грубая сетка проверяет только 1000 и 1800 с. Исходная угроза
    пересекает траекторию без манёвра в t = 5000 с, а на каждый из 12
    грубых кандидатов (2 момента × ±T × 3 модуля) поставлена ловушка,
    пересекающая его траекторию в t = 5800 с. Между узлами грубой сетки
    ловушки уже далеко, и уточнение вокруг ближайших к порогу вариантов
    находит безопасный момент внутри окна.
    """
    sat0 = ref.elements_to_state(7_000e3, 0.0, 0.9, 0.3, 0.0, 0.0)
    limits = models.ManeuverLimits(10.0, 1_000.0, 1_800.0)
    base = dataclasses.replace(
        dangerous_base, horizon_s=6_000.0,
        satellite=models.SpaceObject("sat", sat0), limits=limits,
        forces=models.ForceModel())
    span = (0.0, base.horizon_s)
    nominal = catalog.propagate(base.satellite, base.epoch, span, base.forces)
    grid = catalog.build_rtn_candidates(
        nominal, times_s=catalog.two_stage_times(limits,
                                                 catalog.COARSE_STEP_S),
        magnitudes_mps=[limits.dv_max_mps * f
                        for f in catalog.BUDGET_FRACTIONS],
        directions_rtn=catalog.DIRECTIONS_RTN)
    traps = [_crossing(catalog.propagate(
        base.satellite, base.epoch, span, base.forces,
        impulses=(impulse,)).state_at(5_800.0), 5_800.0) for impulse in grid]
    states = np.array([_crossing(nominal.state_at(5_000.0), 5_000.0),
                       *traps])
    result = catalog.select_maneuver(_catalog(states, base))
    coarse = [c for c in result.checks if c.stage == "грубая сетка"]
    fine = [c for c in result.checks if c.stage == "уточнение"]
    assert len(coarse) == len(grid) == 12
    assert {c.impulse.t_s for c in coarse} == {1_000.0, 1_800.0}
    assert not any(c.admissible for c in coarse)
    assert result.status is models.Status.FEASIBLE
    chosen = next(c for c in result.checks if c.impulse is result.best)
    assert chosen.stage == "уточнение"
    assert limits.t_earliest_s < chosen.impulse.t_s < limits.t_latest_s
    assert _margin(chosen) > base.safe_distance_m
    coarse_dv = {round(c.impulse.dv_mps, 6) for c in coarse}
    assert {round(c.impulse.dv_mps, 6) for c in fine} <= coarse_dv | {
        round(limits.dv_max_mps * f, 6) for f in catalog.FINE_FRACTIONS}
