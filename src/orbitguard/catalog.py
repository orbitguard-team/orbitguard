"""Прототип: скрининг большого каталога и выбор манёвра с учётом соседей.

Расширение сверх задания MVP. Поток данных рассчитан на каталог любого
размера (десятки тысяч спутников, миллионы фрагментов):

1. Каталог — папка с массивами .npy (``states.npy`` (N, 6) в ECI-J2000 на
   эпохе базового сценария, ``ids.npy``, ``kinds.npy``, ``params.npy``) и
   ``meta.json``. Массивы читаются через mmap и обрабатываются чанками,
   поэтому весь каталог в память не загружается.
2. Грубый фильтр: высоты перигея и апогея (задача двух тел) векторно.
   Объект остаётся, если его диапазон высот пересекает диапазон спутника
   с запасом.
3. Скрининг: оставшиеся объекты чанка распространяются аналитически
   (векторный Кеплер, f и g через приращение эксцентрической аномалии)
   на сетке времени. Спутник — тем же RK45, что в MVP: без манёвра и для
   каждого кандидата сразу, за один проход по каталогу. Минимум на шаге
   уточняется линейным относительным движением.
4. Точный расчёт: только пары, у которых оценка ближе радиуса скрининга
   (порог + запас на расхождение моделей), считаются RK45 и
   ``find_closest_approach``.
5. Манёвр: кандидат допустим, если ни одна пара спутник–объект не ближе
   порога с запасом. Из допустимых выбирается минимальный Δv.

Минимум по конечной сетке кандидатов не является доказанным глобальным
оптимумом. Минимальная дистанция детерминирована и не является
вероятностью столкновения. Аналитический скрининг не учитывает
возмущения, поэтому при включённых силах запас скрининга увеличен.
"""

import dataclasses
from contextlib import closing
import json
import math
import pathlib
import sqlite3
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import models
from .conjunction import find_closest_approach
from .constants import EARTH_RADIUS_M, MU_EARTH_M3_S2
from .maneuver import build_rtn_candidates
from .propagation import propagate
from .scenarios import load_scenario

KINDS = ("debris", "satellite", "rocket_body")
# Дрейф высоты за горизонт и изменение орбиты манёвром, м.
ALTITUDE_PAD_M = 10_000.0
# Запас скрининга на расхождение Кеплера и RK45, м.
SCREEN_PAD_M = 5_000.0
SCREEN_PAD_PERTURBED_M = 100_000.0
SCREEN_STEP_S = 60.0
CHUNK = 4_096
KEPLER_ITERATIONS = 20
# Двухэтапный поиск: грубая сетка по окну, затем уточнение вокруг лучших.
COARSE_STEP_S = 900.0
FINE_STEP_S = 60.0
REFINE_SPOTS = 3
FINE_FRACTIONS = tuple(i / 10 for i in range(1, 11))
# Сетка grid_candidates (для явной передачи кандидатов).
TIME_SAMPLES = 3
BUDGET_FRACTIONS = (0.2, 0.5, 1.0)
DIRECTIONS_RTN = ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0))
SQLITE_SCHEMA_VERSION = 1


@dataclasses.dataclass(frozen=True)
class Catalog:  # pylint: disable=too-many-instance-attributes
    """Каталог объектов на эпохе базового сценария.

    Attributes:
        name: Имя каталога.
        base: Спутник, эпоха, горизонт, порог, окно и силы.
        ids: (N,) целые идентификаторы.
        kinds: (N,) коды типов, индекс в KINDS.
        states: (N, 6) ECI, м и м/с; может быть np.memmap.
        params: (N, 3) mass_kg, area_m2, cd или None.
        names: Имена отдельных объектов по id.
        source: Происхождение данных.
    """

    name: str
    base: models.Scenario
    ids: np.ndarray
    kinds: np.ndarray
    states: np.ndarray
    params: np.ndarray | None = None
    names: dict[int, str] = dataclasses.field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        count = len(self.ids)
        if count == 0:
            raise ValueError("Каталог пуст")
        if self.states.shape != (count, 6) or len(self.kinds) != count:
            raise ValueError("Размеры ids, kinds и states не совпадают")
        if self.params is not None and self.params.shape != (count, 3):
            raise ValueError("params должен иметь форму (N, 3)")

    def label(self, index: int) -> str:
        """Имя объекта по индексу.

        Args:
            index: Индекс в каталоге.

        Returns:
            Имя из names или «Объект id».
        """
        ident = int(self.ids[index])
        return self.names.get(ident, f"Объект {ident}")

    def kind(self, index: int) -> str:
        """Тип объекта по индексу.

        Args:
            index: Индекс в каталоге.

        Returns:
            Строка из KINDS.
        """
        return KINDS[int(self.kinds[index])]

    def body(self, index: int) -> models.SpaceObject:
        """Объект для точного RK45.

        Args:
            index: Индекс в каталоге.

        Returns:
            SpaceObject с параметрами тела, если они заданы.
        """
        physics = {}
        if self.params is not None:
            mass, area, drag = (float(x) for x in self.params[index])
            physics = {"mass_kg": mass, "area_m2": area, "cd": drag}
        return models.SpaceObject(self.label(index),
                                  np.asarray(self.states[index]), **physics)


@dataclasses.dataclass(frozen=True)
class NeighborRow:
    """Строка таблицы «сосед → минимум до/после», дистанции точные, м.

    None означает, что скрининг не нашёл этот объект ближе радиуса.
    """

    name: str
    kind: str
    band_km: tuple[float, float]
    before: models.Approach | None
    after: models.Approach | None


@dataclasses.dataclass(frozen=True)
class CandidateCheck:
    """Кандидат и ближайший объект после манёвра."""

    impulse: models.Impulse
    admissible: bool
    rtn_mps: tuple[float, float, float] | None = None
    worst_name: str = ""
    worst: models.Approach | None = None
    reason: str = ""
    stage: str = ""


@dataclasses.dataclass(frozen=True)
class Stats:
    """Счётчики воронки фильтров."""

    total: int
    open_orbits: int
    after_altitude: int
    flagged: int
    screen_radius_m: float


@dataclasses.dataclass(frozen=True)
class FleetResult:
    """Исход выбора манёвра против каталога."""

    status: models.Status
    best: models.Impulse | None
    threats: tuple[str, ...]
    rows: tuple[NeighborRow, ...]
    stats: Stats | None
    checks: tuple[CandidateCheck, ...] = ()
    naive: models.Impulse | None = None
    message: str = ""


def altitude_bands_m(states: np.ndarray) -> np.ndarray:
    """Высоты перигея и апогея над сферой, векторно.

    Args:
        states: (N, 6) ECI, м и м/с.

    Returns:
        (N, 2) перигей и апогей, м; для незамкнутых орбит NaN.
    """
    position, velocity = states[:, :3], states[:, 3:]
    radius = np.linalg.norm(position, axis=1)
    energy = np.einsum("ij,ij->i", velocity, velocity) / 2 - (
        MU_EARTH_M3_S2 / radius)
    moment = np.cross(position, velocity)
    ecc = np.linalg.norm(np.cross(velocity, moment) / MU_EARTH_M3_S2
                         - position / radius[:, None], axis=1)
    closed = (energy < 0) & (ecc < 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sma = np.where(closed, -MU_EARTH_M3_S2 / (2 * energy), np.nan)
    return np.column_stack((sma * (1 - ecc), sma * (1 + ecc))) - EARTH_RADIUS_M


def kepler_states(states: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Аналитическое распространение замкнутых орбит в центральном поле.

    Используются f и g через приращение эксцентрической аномалии ΔE,
    без особенностей для круговых и экваториальных орбит.

    Args:
        states: (C, 6) ECI на t = 0, м и м/с; только эллиптические орбиты.
        times_s: (T,) моменты от эпохи, с.

    Returns:
        (C, T, 6) состояния, м и м/с.
    """
    r0v, v0v = states[:, None, :3], states[:, None, 3:]
    r0 = np.linalg.norm(states[:, :3], axis=1)[:, None]
    speed2 = np.einsum("ij,ij->i", states[:, 3:], states[:, 3:])[:, None]
    sma = 1 / (2 / r0 - speed2 / MU_EARTH_M3_S2)
    sigma = np.einsum("ij,ij->i", states[:, :3], states[:, 3:])[:, None] / (
        np.sqrt(MU_EARTH_M3_S2))
    root_a = np.sqrt(sma)
    mean = np.sqrt(MU_EARTH_M3_S2 / sma**3) * times_s[None, :]
    ecos, esin = 1 - r0 / sma, sigma / root_a
    delta = mean.copy()
    for _ in range(KEPLER_ITERATIONS):
        sin_d, cos_d = np.sin(delta), np.cos(delta)
        residual = delta - ecos * sin_d + esin * (1 - cos_d) - mean
        delta -= residual / (1 - ecos * cos_d + esin * sin_d)
    sin_d, cos_d = np.sin(delta), np.cos(delta)
    radius = sma + (r0 - sma) * cos_d + sigma * root_a * sin_d
    f = 1 - sma / r0 * (1 - cos_d)
    g = times_s[None, :] - np.sqrt(sma**3 / MU_EARTH_M3_S2) * (delta - sin_d)
    f_dot = -np.sqrt(MU_EARTH_M3_S2 * sma) * sin_d / (radius * r0)
    g_dot = 1 - sma / radius * (1 - cos_d)
    position = f[..., None] * r0v + g[..., None] * v0v
    velocity = f_dot[..., None] * r0v + g_dot[..., None] * v0v
    return np.concatenate((position, velocity), axis=2)


def linear_minima(relative: np.ndarray, step_s: float) -> np.ndarray:
    """Минимум дистанции около каждого узла по линейному движению.

    Args:
        relative: (..., T, 6) относительные состояния, м и м/с.
        step_s: Шаг сетки, с.

    Returns:
        (...,) минимальная дистанция по всем узлам, м.
    """
    position, velocity = relative[..., :3], relative[..., 3:]
    speed2 = np.maximum(np.einsum("...i,...i->...", velocity, velocity), 1e-12)
    tau = np.clip(-np.einsum("...i,...i->...", position, velocity) / speed2,
                  -step_s / 2, step_s / 2)
    distance = np.linalg.norm(position + velocity * tau[..., None], axis=-1)
    return distance.min(axis=-1)


def node_minima(relative: np.ndarray, step_s: float) -> np.ndarray:
    """Минимум дистанции около каждого узла по линейному движению.

    Args:
        relative: (..., T, 6) относительные состояния, м и м/с.
        step_s: Шаг сетки, с.

    Returns:
        (..., T) минимум на полушаге вокруг каждого узла, м.
    """
    return linear_minima(relative[..., None, :], step_s)


def _windows(times_s: np.ndarray, close: np.ndarray,
             step_s: float) -> list[tuple[float, float]]:
    """Объединённые окна ±шаг вокруг узлов, где оценка ближе радиуса.

    Args:
        times_s: (T,) сетка, с.
        close: (T,) признак узла ближе радиуса.
        step_s: Шаг сетки, с.

    Returns:
        Непересекающиеся окна (начало, конец), с.
    """
    first, last = float(times_s[0]), float(times_s[-1])
    merged: list[list[float]] = []
    for time in times_s[close]:
        low, high = max(first, time - step_s), min(last, time + step_s)
        if merged and low <= merged[-1][1]:
            merged[-1][1] = high
        else:
            merged.append([low, high])
    return [tuple(pair) for pair in merged]


def rtn_components(trajectory: models.Trajectory,
                   impulse: models.Impulse) -> tuple[float, float, float]:
    """Компоненты импульса в базисе RTN по левому пределу состояния.

    Args:
        trajectory: Траектория спутника без манёвра.
        impulse: Импульс ECI.

    Returns:
        (R, T, N), м/с.
    """
    state = trajectory.state_at(impulse.t_s, side="left")
    radial = state[:3] / np.linalg.norm(state[:3])
    normal = np.cross(state[:3], state[3:])
    normal = normal / np.linalg.norm(normal)
    basis = (radial, np.cross(normal, radial), normal)
    return tuple(float(axis @ impulse.dv_eci_mps) for axis in basis)


def grid_candidates(
    trajectory: models.Trajectory, limits: models.ManeuverLimits,
) -> tuple[models.Impulse, ...]:
    """Сетка RTN-импульсов прототипа в окне манёвра.

    Args:
        trajectory: Траектория спутника без манёвра.
        limits: Бюджет Δv и окно импульса.

    Returns:
        Импульсы ECI; пустой кортеж при нулевом бюджете.
    """
    if limits.dv_max_mps <= 0:
        return ()
    times = np.unique(np.linspace(limits.t_earliest_s, limits.t_latest_s,
                                  TIME_SAMPLES))
    return build_rtn_candidates(
        trajectory, times_s=times.tolist(),
        magnitudes_mps=[limits.dv_max_mps * f for f in BUDGET_FRACTIONS],
        directions_rtn=[np.array(d) for d in DIRECTIONS_RTN],
    )


def screen(catalog: Catalog, tracks: np.ndarray, times_s: np.ndarray,
           radius_m: float, *, chunk: int = CHUNK,
           ) -> tuple[list[dict[int, float]], Stats,
                      list[dict[int, list[tuple[float, float]]]]]:
    """Один проход по каталогу для всех траекторий спутника.

    Args:
        catalog: Каталог; states читаются чанками.
        tracks: (K, T, 6) траектории спутника на сетке times_s.
        times_s: (T,) равномерная сетка, с.
        radius_m: Радиус скрининга, м.
        chunk: Объектов в чанке.

    Returns:
        Для каждой траектории {индекс объекта: оценка минимума, м},
        счётчики воронки и окна времени для точного расчёта по каждой
        паре (незамкнутая орбита — весь интервал).
    """
    step = float(times_s[1] - times_s[0])
    # Диапазон по всем узлам всех траекторий: импульс позже t = 0 меняет
    # орбиту, и состояние на t = 0 его не отражает.
    samples = tracks.reshape(-1, 6)
    sat_band = altitude_bands_m(samples)
    heights = np.linalg.norm(samples[:, :3], axis=1) - EARTH_RADIUS_M
    pad = radius_m + ALTITUDE_PAD_M
    low = min(float(np.nanmin(sat_band[:, 0], initial=np.inf)),
              float(heights.min())) - pad
    high = (np.inf if np.isnan(sat_band).any()
            else max(float(sat_band[:, 1].max()), float(heights.max())) + pad)
    flagged: list[dict[int, float]] = [{} for _ in tracks]
    windows: list[dict[int, list[tuple[float, float]]]] = [
        {} for _ in tracks]
    whole = [(float(times_s[0]), float(times_s[-1]))]
    total, open_orbits, kept = len(catalog.ids), 0, 0
    for start in range(0, total, chunk):
        states = np.asarray(catalog.states[start:start + chunk],
                            dtype=float)
        bands = altitude_bands_m(states)
        closed = np.isfinite(bands).all(axis=1)
        # Незамкнутые орбиты Кеплер-скрининг не покрывает: сразу в RK45.
        for local in np.flatnonzero(~closed):
            for found, spans in zip(flagged, windows):
                found[start + int(local)] = math.nan
                spans[start + int(local)] = whole
        open_orbits += int((~closed).sum())
        mask = closed & (bands[:, 0] <= high) & (bands[:, 1] >= low)
        index = np.flatnonzero(mask)
        kept += index.size
        if not index.size:
            continue
        objects = kepler_states(states[index], times_s)
        for k, track in enumerate(tracks):
            nodes = node_minima(objects - track[None], step)
            minima = nodes.min(axis=1)
            for local in np.flatnonzero(minima < radius_m):
                key = start + int(index[local])
                flagged[k][key] = float(minima[local])
                windows[k][key] = _windows(times_s, nodes[local] < radius_m,
                                           step)
    union = set().union(*flagged)
    return (flagged, Stats(total, open_orbits, kept, len(union), radius_m),
            windows)


def two_stage_times(limits: models.ManeuverLimits,
                    step_s: float) -> list[float]:
    """Узлы грубой сетки по окну манёвра, включая обе границы.

    Args:
        limits: Окно манёвра.
        step_s: Шаг грубой сетки, с.

    Returns:
        Моменты импульса, с.
    """
    times = np.arange(limits.t_earliest_s, limits.t_latest_s, step_s)
    return sorted({*times.tolist(), limits.t_latest_s})


def refine_candidates(
    trajectory: models.Trajectory, limits: models.ManeuverLimits,
    spots: Sequence["CandidateCheck"], *, cheaper: bool,
) -> tuple[models.Impulse, ...]:
    """Кандидаты второго этапа вокруг перспективных точек грубой сетки.

    Время перебирается с шагом FINE_STEP_S в пределах ±половины грубого
    шага, направление берётся у точки. Модуль: модуль точки и соседний
    по сетке FINE_FRACTIONS — меньший, если точка допустима (ищем
    дешевле), или больший, если нет (ищем допустимый).

    Args:
        trajectory: Траектория спутника без манёвра.
        limits: Бюджет Δv и окно.
        spots: Перспективные кандидаты первого этапа.
        cheaper: True — искать дешевле, False — сильнее.

    Returns:
        Импульсы ECI без повторов.
    """
    levels = [limits.dv_max_mps * f for f in FINE_FRACTIONS]
    half = COARSE_STEP_S / 2
    result: dict[tuple[float, float, int], models.Impulse] = {}
    for spot in spots:
        dv = spot.impulse.dv_mps
        if cheaper:
            other = [v for v in levels if v < dv - 1e-9][-1:]
        else:
            other = [v for v in levels if v > dv + 1e-9][:1]
        sign = 1 if spot.rtn_mps and spot.rtn_mps[1] > 0 else -1
        offsets = np.arange(-half, half + 1e-9, FINE_STEP_S)
        times = [t for t in (spot.impulse.t_s + offsets).tolist()
                 if limits.t_earliest_s <= t <= limits.t_latest_s]
        for impulse in build_rtn_candidates(
                trajectory, times_s=times, magnitudes_mps=[dv, *other],
                directions_rtn=[np.array((0.0, float(sign), 0.0))]):
            key = (round(impulse.t_s, 6), round(impulse.dv_mps, 9), sign)
            result.setdefault(key, impulse)
    return tuple(result.values())


# Шаги пайплайна держим в одной функции, чтобы журнал был виден целиком.
def select_maneuver(  # pylint: disable=too-many-locals,too-many-statements
    catalog: Catalog,
    *,
    candidates: Sequence[models.Impulse] | None = None,
    chunk: int = CHUNK,
) -> FleetResult:
    """Скрининг каталога и выбор манёвра без новых опасных сближений.

    Без явных кандидатов поиск двухэтапный: грубая сетка по окну с шагом
    COARSE_STEP_S, затем уточнение с шагом FINE_STEP_S вокруг REFINE_SPOTS
    лучших точек. Лучшие — самые дешёвые допустимые; если допустимых нет,
    то те, что ближе всего подошли к порогу. При равном Δv выбирается
    вариант с большим запасом до ближайшего объекта.

    Args:
        catalog: Спутник, пороги и объекты каталога.
        candidates: Импульсы ECI; если заданы, проверяются только они.
        chunk: Объектов в чанке скрининга.

    Returns:
        Статус, выбранный импульс, таблица соседей и журнал кандидатов.
        naive — импульс, который выбрал бы поиск только против исходных
        угроз, без проверки соседей.
    """
    base = catalog.base
    span = (0.0, base.horizon_s)
    numerics = base.numerics
    forces = base.forces
    limits = base.limits
    perturbed = forces.j2 or forces.drag or forces.moon or forces.sun
    radius = base.safe_distance_m + (
        SCREEN_PAD_PERTURBED_M if perturbed else SCREEN_PAD_M)
    count = max(2, int(np.ceil(base.horizon_s / SCREEN_STEP_S)) + 1)
    times = np.linspace(0.0, base.horizon_s, count)
    bodies: dict[int, models.Trajectory] = {}

    def track(obj: models.SpaceObject,
              impulses: tuple[models.Impulse, ...] = ()) -> models.Trajectory:
        """RK45 на горизонте базового сценария.

        Args:
            obj: Объект с начальным состоянием.
            impulses: Импульсы спутника, не более одного.

        Returns:
            Траектория в ECI-J2000.
        """
        return propagate(obj, base.epoch, span, forces,
                         numerics=numerics, impulses=impulses)

    def precise(sats: list[models.Trajectory]
                ) -> tuple[list[dict[int, models.ConjunctionResult]], Stats]:
        """Скрининг и точный расчёт помеченных пар в их окнах.

        Args:
            sats: Траектории спутника.

        Returns:
            Точные результаты по каждой траектории и счётчики.
        """
        tracks = np.array([[sat.state_at(t) for t in times] for sat in sats])
        _, stats, windows = screen(catalog, tracks, times, radius,
                                   chunk=chunk)
        out = []
        for sat, spans in zip(sats, windows):
            found = {}
            for index, parts in spans.items():
                if index not in bodies:
                    bodies[index] = track(catalog.body(index))
                found[index] = min(
                    (find_closest_approach(
                        sat, bodies[index], base.safe_distance_m, part,
                        numerics=numerics) for part in parts),
                    key=lambda res: res.closest.distance_m)
            out.append(found)
        return out, stats

    try:
        nominal = track(base.satellite)
        before_all, stats = precise([nominal])
    except models.PropagationError as exc:
        return FleetResult(models.Status.PROPAGATION_FAILED, None, (), (),
                           None, message=f"Сбой распространения: {exc}")
    before = before_all[0]
    threats = [i for i, res in before.items() if not res.accepted]

    def rows(after: dict[int, models.ConjunctionResult] | None
             ) -> tuple[NeighborRow, ...]:
        """Таблица по объектам, найденным скринингом.

        Args:
            after: Точные результаты для выбранного манёвра или None.

        Returns:
            Строки, отсортированные по наименьшей дистанции.
        """
        shown = sorted(set(before) | set(after or {}), key=lambda i: min(
            res[i].closest.distance_m for res in (before, after or {})
            if i in res))
        table = []
        for index in shown:
            band = altitude_bands_m(np.asarray(catalog.states[index:index + 1],
                                               dtype=float))[0] / 1000
            table.append(NeighborRow(
                catalog.label(index), catalog.kind(index),
                (float(band[0]), float(band[1])),
                before[index].closest if index in before else None,
                after[index].closest if after and index in after else None,
            ))
        return tuple(table)

    names = tuple(catalog.label(i) for i in threats)
    if not threats:
        return FleetResult(models.Status.ALREADY_SAFE, None, (), rows(None),
                           stats)

    checks: list[CandidateCheck] = []
    results: dict[int, dict[int, models.ConjunctionResult]] = {}

    def evaluate(batch: Sequence[models.Impulse], stage: str) -> None:
        """Проверяет пакет кандидатов и дописывает журнал.

        Args:
            batch: Импульсы ECI.
            stage: Этап поиска для журнала.

        Raises:
            PropagationError: Сбой распространения соседа.
        """
        pending: list[tuple[int, models.Trajectory]] = []
        for impulse in batch:
            reason = ""
            if not limits.t_earliest_s <= impulse.t_s <= limits.t_latest_s:
                reason = "Время импульса вне окна манёвра"
            elif impulse.dv_mps > limits.dv_max_mps:
                reason = "Превышен предел Δv"
            else:
                try:
                    pending.append((len(checks),
                                    track(base.satellite, (impulse,))))
                except models.PropagationError as exc:
                    reason = f"Сбой распространения: {exc}"
            inside = 0.0 <= impulse.t_s <= base.horizon_s
            checks.append(CandidateCheck(
                impulse, False,
                rtn_components(nominal, impulse) if inside else None,
                reason=reason, stage=stage))
        if not pending:
            return
        found, _ = precise([sat for _, sat in pending])
        for (position, _), after in zip(pending, found):
            bad = [i for i, res in after.items() if not res.accepted]
            worst = min(after, default=None,
                        key=lambda i, res=after: res[i].closest.distance_m)
            if not bad:
                reason = ""
            elif any(i in threats for i in bad):
                reason = "Исходная угроза не устранена"
            else:
                reason = "Новое сближение с соседом"
            checks[position] = dataclasses.replace(
                checks[position], admissible=not bad,
                worst_name=catalog.label(worst) if worst is not None else "",
                worst=after[worst].closest if worst is not None else None,
                reason=reason)
            results[position] = after

    def key(position: int) -> tuple[float, float, float]:
        """Порядок выбора: меньший Δv, затем больший запас, затем раньше.

        Args:
            position: Индекс в журнале.

        Returns:
            Ключ сортировки; Δv округлён до 1e-9 м/с.
        """
        check = checks[position]
        margin = check.worst.distance_m if check.worst else math.inf
        return (round(check.impulse.dv_mps, 9), -margin, check.impulse.t_s)

    try:
        if candidates is not None:
            evaluate(candidates, "заданный")
        elif limits.dv_max_mps > 0:
            evaluate(build_rtn_candidates(
                nominal, times_s=two_stage_times(limits, COARSE_STEP_S),
                magnitudes_mps=[limits.dv_max_mps * f
                                for f in BUDGET_FRACTIONS],
                directions_rtn=[np.array(d) for d in DIRECTIONS_RTN],
            ), "грубая сетка")
            safe = sorted((i for i in results if checks[i].admissible),
                          key=key)
            if safe:
                spots, cheaper = safe[:REFINE_SPOTS], True
            else:
                spots = sorted(results, key=lambda i: -(
                    checks[i].worst.distance_m if checks[i].worst
                    else math.inf))[:REFINE_SPOTS]
                cheaper = False
            known = {(c.impulse.t_s, round(c.impulse.dv_mps, 9),
                      c.rtn_mps[1] > 0 if c.rtn_mps else None)
                     for c in checks}
            extra = [imp for imp in refine_candidates(
                nominal, limits, [checks[i] for i in spots], cheaper=cheaper)
                if (imp.t_s, round(imp.dv_mps, 9),
                    rtn_components(nominal, imp)[1] > 0) not in known]
            evaluate(extra, "уточнение")
    except models.PropagationError as exc:
        return FleetResult(models.Status.PROPAGATION_FAILED, None, (), (),
                           stats, message=f"Сбой распространения: {exc}")

    final = tuple(checks)
    safe_best = min((i for i in results if final[i].admissible),
                    key=key, default=None)
    naive = min((i for i, res in results.items()
                 if all(t not in res or res[t].accepted for t in threats)),
                key=lambda i: (round(final[i].impulse.dv_mps, 9),
                               final[i].impulse.t_s), default=None)
    naive_impulse = final[naive].impulse if naive is not None else None
    if safe_best is None:
        return FleetResult(models.Status.NO_FEASIBLE_CANDIDATE, None, names,
                           rows(None), stats, final, naive_impulse)
    return FleetResult(models.Status.FEASIBLE, final[safe_best].impulse,
                       names, rows(results[safe_best]), stats, final,
                       naive_impulse)


def save_catalog(directory: str | pathlib.Path, *, name: str,
                 base_scenario: str, ids: np.ndarray, kinds: np.ndarray,
                 states: np.ndarray, params: np.ndarray | None = None,
                 names: dict[int, str] | None = None,
                 source: str = "") -> None:
    """Пишет каталог в папку: массивы .npy и meta.json.

    Args:
        directory: Папка каталога.
        name: Имя каталога.
        base_scenario: Путь к базовому сценарию относительно папки.
        ids: (N,) идентификаторы.
        kinds: (N,) коды типов KINDS.
        states: (N, 6) ECI, м и м/с.
        params: (N, 3) mass_kg, area_m2, cd.
        names: Имена отдельных объектов.
        source: Происхождение данных.
    """
    directory = pathlib.Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "ids.npy", np.asarray(ids, dtype=np.int64))
    np.save(directory / "kinds.npy", np.asarray(kinds, dtype=np.int8))
    np.save(directory / "states.npy", np.asarray(states, dtype=np.float64))
    if params is not None:
        np.save(directory / "params.npy", np.asarray(params, dtype=float))
    meta = {"schema_version": 1, "name": name, "base_scenario": base_scenario,
            "synthetic": True, "source": source, "count": len(ids),
            "names": {str(k): v for k, v in (names or {}).items()}}
    (directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")


def load_catalog(directory: str | pathlib.Path) -> Catalog:
    """Читает каталог; states и params открываются через mmap.

    Args:
        directory: Папка с meta.json и массивами .npy.

    Returns:
        Каталог с базовым сценарием.

    Raises:
        ValueError: Неверная структура.
        OSError: Файлы недоступны.
    """
    directory = pathlib.Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema_version") != 1:
        raise ValueError("schema_version каталога должен быть 1")
    params_path = directory / "params.npy"
    return Catalog(
        meta["name"], load_scenario(directory / meta["base_scenario"]),
        np.load(directory / "ids.npy"), np.load(directory / "kinds.npy"),
        np.load(directory / "states.npy", mmap_mode="r"),
        np.load(params_path, mmap_mode="r") if params_path.exists() else None,
        {int(k): v for k, v in meta.get("names", {}).items()},
        meta.get("source", ""),
    )


def save_catalog_sqlite(path: str | pathlib.Path, catalog: Catalog, *,
                        base_scenario: str) -> None:
    """Сохраняет каталог в SQLite с состояниями ECI в СИ.

    База предназначена для компактных демо-каталогов. Для больших наборов
    ``.npy`` с mmap остаётся более подходящим форматом хранения.

    Args:
        path: Путь к файлу базы.
        catalog: Данные каталога и метаданные объектов.
        base_scenario: Путь к сценарию относительно файла базы.

    Raises:
        ValueError: Некорректные типы или нечисловые состояния.
        OSError: Файл базы недоступен.
        sqlite3.Error: Ошибка записи SQLite.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = np.asarray(catalog.states, dtype=np.float64)
    ids = np.asarray(catalog.ids, dtype=np.int64)
    kinds = np.asarray(catalog.kinds, dtype=np.int64)
    params = (None if catalog.params is None
              else np.asarray(catalog.params, dtype=np.float64))
    if (states.shape != (len(ids), 6) or kinds.shape != (len(ids),)
            or (params is not None and params.shape != (len(ids), 3))):
        raise ValueError("Размеры массива каталога не совпадают")
    if (not np.isfinite(states).all() or np.any(kinds < 0)
            or np.any(kinds >= len(KINDS))):
        raise ValueError("Каталог содержит некорректные состояния или типы")
    if params is not None and not np.isfinite(params).all():
        raise ValueError("Параметры объектов должны быть конечными числами")

    metadata = {
        "schema_version": str(SQLITE_SCHEMA_VERSION),
        "name": catalog.name,
        "base_scenario": base_scenario,
        "epoch_utc": catalog.base.epoch.isoformat(),
        "synthetic": "true",
        "source": catalog.source,
        "frame": "ECI-J2000",
        "position_unit": "m",
        "velocity_unit": "m/s",
        "time_unit": "s",
        "count": str(len(ids)),
    }
    rows = []
    for index, ident in enumerate(ids):
        physics = ((None, None, None) if params is None
                   else tuple(float(x) for x in params[index]))
        rows.append((
            index, int(ident), KINDS[int(kinds[index])],
            catalog.label(index), *map(float, states[index]), *physics,
        ))

    with closing(sqlite3.connect(path)) as connection:
        connection.execute(
            f"PRAGMA user_version = {SQLITE_SCHEMA_VERSION}"
        )
        connection.executescript("""
            DROP TABLE IF EXISTS catalog_objects;
            DROP TABLE IF EXISTS catalog_metadata;
            CREATE TABLE catalog_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE catalog_objects (
                catalog_order INTEGER NOT NULL UNIQUE,
                object_id INTEGER PRIMARY KEY,
                kind TEXT NOT NULL CHECK(kind IN
                    ('debris', 'satellite', 'rocket_body')),
                name TEXT NOT NULL,
                rx_m REAL NOT NULL, ry_m REAL NOT NULL, rz_m REAL NOT NULL,
                vx_mps REAL NOT NULL, vy_mps REAL NOT NULL,
                vz_mps REAL NOT NULL,
                mass_kg REAL, area_m2 REAL, cd REAL,
                CHECK ((mass_kg IS NULL AND area_m2 IS NULL AND cd IS NULL)
                    OR (mass_kg IS NOT NULL AND area_m2 IS NOT NULL
                    AND cd IS NOT NULL))
            );
            CREATE INDEX catalog_objects_kind_idx ON catalog_objects(kind);
        """)
        connection.executemany(
            "INSERT INTO catalog_metadata(key, value) VALUES (?, ?)",
            metadata.items(),
        )
        connection.executemany(
            """INSERT INTO catalog_objects(
                catalog_order, object_id, kind, name, rx_m, ry_m, rz_m,
                vx_mps, vy_mps, vz_mps, mass_kg, area_m2, cd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        connection.commit()


def load_catalog_sqlite(path: str | pathlib.Path) -> Catalog:
    """Читает SQLite-каталог и возвращает общий интерфейс Catalog.

    Данные преобразуются в массивы, совместимые с текущим векторным
    скринингом. Использовать этот загрузчик для миллионов строк не следует:
    в таком случае нужно оставить потоковое чтение через mmap.

    Args:
        path: SQLite-файл с таблицами catalog_metadata и catalog_objects.

    Returns:
        Каталог с базовым сценарием.

    Raises:
        ValueError: Неподдерживаемая схема, пустой/неполный каталог.
        OSError: Файл базы или сценарий недоступен.
        sqlite3.Error: База повреждена или имеет неверную структуру.
    """
    path = pathlib.Path(path)
    database_uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != SQLITE_SCHEMA_VERSION:
            raise ValueError(
                f"Версия SQLite-каталога {version}; ожидается "
                f"{SQLITE_SCHEMA_VERSION}"
            )
        metadata = dict(connection.execute(
            "SELECT key, value FROM catalog_metadata"))
        required = {"schema_version", "name", "base_scenario", "epoch_utc",
                    "synthetic", "source", "frame", "position_unit",
                    "velocity_unit", "time_unit", "count"}
        missing = required - metadata.keys()
        if missing:
            raise ValueError("В метаданных SQLite-каталога нет полей: "
                             + ", ".join(sorted(missing)))
        if metadata["schema_version"] != str(SQLITE_SCHEMA_VERSION):
            raise ValueError("Версия схемы в метаданных не совпадает")
        if (metadata["frame"] != "ECI-J2000"
                or metadata["position_unit"] != "m"
                or metadata["velocity_unit"] != "m/s"
                or metadata["time_unit"] != "s"):
            raise ValueError(
                "Каталог должен хранить ECI-J2000, м, м/с и секунды"
            )
        rows = connection.execute(
            """SELECT object_id, kind, name, rx_m, ry_m, rz_m,
                      vx_mps, vy_mps, vz_mps, mass_kg, area_m2, cd
               FROM catalog_objects ORDER BY catalog_order""").fetchall()

    if not rows:
        raise ValueError("SQLite-каталог пуст")
    if int(metadata["count"]) != len(rows):
        raise ValueError("Число объектов не совпадает с метаданными")
    kind_to_code = {kind: index for index, kind in enumerate(KINDS)}
    try:
        ids = np.asarray([row[0] for row in rows], dtype=np.int64)
        kinds = np.asarray([kind_to_code[row[1]] for row in rows],
                           dtype=np.int8)
        states = np.asarray([row[3:9] for row in rows], dtype=np.float64)
        physics = [row[9:12] for row in rows]
        names = {int(row[0]): str(row[2]) for row in rows}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("В SQLite-каталоге есть некорректные записи") from exc
    if not np.isfinite(states).all():
        raise ValueError("В SQLite-каталоге есть нечисловое состояние")
    has_params = [all(value is not None for value in row) for row in physics]
    if any(has_params) and not all(has_params):
        raise ValueError("Параметры тела должны быть заполнены у всех объектов")
    params = (np.asarray(physics, dtype=np.float64) if all(has_params)
              else None)
    if params is not None and not np.isfinite(params).all():
        raise ValueError("Параметры объектов должны быть конечными числами")
    base_path = path.parent / metadata["base_scenario"]
    base = load_scenario(base_path)
    if metadata["epoch_utc"] != base.epoch.isoformat():
        raise ValueError("Эпоха каталога не совпадает с базовым сценарием")
    return Catalog(
        metadata["name"], base, ids, kinds, states,
        params, names, metadata["source"],
    )



def _approach(item: models.Approach | None) -> dict[str, float] | None:
    """Сближение для JSON.

    Args:
        item: Сближение или None.

    Returns:
        Словарь полей или None.
    """
    return dataclasses.asdict(item) if item else None


def _impulse(item: models.Impulse | None) -> dict[str, Any] | None:
    """Импульс для JSON.

    Args:
        item: Импульс или None.

    Returns:
        Словарь с t_s, dv_eci_mps, dv_mps или None.
    """
    if item is None:
        return None
    return {"t_s": item.t_s, "dv_eci_mps": item.dv_eci_mps.tolist(),
            "dv_mps": item.dv_mps}


def report(catalog: Catalog, result: FleetResult) -> dict[str, Any]:
    """Отчёт для экспорта JSON.

    Args:
        catalog: Исходный каталог.
        result: Результат select_maneuver.

    Returns:
        Словарь, сериализуемый json.dumps.
    """
    base = catalog.base
    return {
        "catalog": catalog.name, "epoch": base.epoch.isoformat(),
        "frame": base.frame, "horizon_s": base.horizon_s,
        "safe_distance_m": base.safe_distance_m,
        "forces": dataclasses.asdict(base.forces),
        "screening": (dataclasses.asdict(result.stats)
                      if result.stats else None),
        "status": result.status.value, "best": _impulse(result.best),
        "naive_threats_only": _impulse(result.naive),
        "threats": list(result.threats),
        "neighbors": [{
            "name": row.name, "kind": row.kind,
            # Для незамкнутой орбиты границы не определены: null, не NaN.
            "band_km": [x if math.isfinite(x) else None
                        for x in row.band_km],
            "before": _approach(row.before), "after": _approach(row.after),
        } for row in result.rows],
        "candidates": [{
            "impulse": _impulse(check.impulse), "rtn_mps": (
                list(check.rtn_mps) if check.rtn_mps else None),
            "admissible": check.admissible, "worst": check.worst_name,
            "worst_approach": _approach(check.worst), "reason": check.reason,
        } for check in result.checks],
        "message": result.message,
    }
