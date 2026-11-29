"""Прототип: вероятность столкновения Pc методом Монте-Карло.

Расширение сверх задания MVP. Детерминированная минимальная дистанция
не учитывает ошибку знания орбит. Здесь ошибки положения и скорости обоих
объектов моделируются гауссовым шумом, и для каждого испытания
считается промах. Pc — вероятность промаха меньше суммарного радиуса
объектов (hard-body radius); отдельно считается доля испытаний, где
нарушен порог безопасности.

Pc около порога 1e-4 прямым подсчётом попаданий требует миллионов
испытаний. Поэтому Pc оценивается условным Монте-Карло (Rao–Blackwell):
разыгрывается ошибка спутника, а по ошибке положения объекта вероятность
попадания в круг радиуса R в плоскости сближения берётся точно
(квадратура Гаусса–Лежандра по кругу, векторно по испытаниям). Оценка
несмещённая, а её разброс на порядки меньше, чем у подсчёта попаданий;
прямой подсчёт тоже возвращается для сверки. Решение по порогу Pc
принимается с запасом PC_SIGMAS стандартных ошибок оценки.

Оптимизация:

* RK45 только для номинала: спутник без манёвра и с манёвром и объекты,
  которые скрининг нашёл рядом (таблица соседей select_maneuver).
* Испытания не распространяются численно. Ошибка задаётся либо сразу на
  момент сближения (TCA), как ковариация в CDM, либо на эпохе t = 0 и
  переносится до TCA матрицей перехода задачи двух тел вокруг номинала
  RK45 (центральные разности catalog.kepler_states, 12 состояний на
  участок): одно матричное умножение на все испытания.
* Около TCA движение считается прямолинейным (короткое сближение, как в
  2D-методе NASA CARA): промах = |r + v τ|, τ = −r·v / |v|².
* Испытания идут чанками фиксированного размера, память не растёт с
  числом испытаний.

Ограничения: шум независимый по осям RTN, без корреляций между
объектами; перенос ошибки с эпохи линейный и без возмущений (J2 и др.)
в самой ошибке, номинал при этом считается с включёнными силами.
Учитываются только объекты, найденные скринингом рядом со спутником.
"""

import dataclasses
import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import norm

from . import catalog as fleet
from . import models
from .conjunction import find_closest_approach
from .propagation import propagate

# Порог NASA CARA для манёвра уклонения.
CARA_PC_LIMIT = 1e-4
# Запас решения по порогу в стандартных ошибках оценки Pc.
PC_SIGMAS = 3.0
# Узлы квадратуры Гаусса–Лежандра для вероятности круга: меньше узлов,
# когда круг мал относительно σ (ошибка ~1e-7 при R = 0.2σ).
GAUSS_NODES = 32
GAUSS_NODES_SMALL = 8
SMALL_CIRCLE = 0.25
SAMPLE_CHUNK = 100_000
HISTOGRAM_SAMPLES = 20_000
MAX_PAIRS = 10
MAX_ALTERNATIVES = 20
# Полуширина окна поиска TCA для другого кандидата, с.
TCA_WINDOW_S = 600.0
# Шаги центральных разностей для матрицы перехода.
FD_POSITION_M = 10.0
FD_VELOCITY_MPS = 0.01


@dataclasses.dataclass(frozen=True)
class Uncertainty:  # pylint: disable=too-many-instance-attributes
    """Ошибки знания орбит и параметры испытаний.

    Attributes:
        satellite_rtn_m: 1σ положения спутника по осям R, T, N, м.
        object_rtn_m: 1σ положения объекта каталога по R, T, N, м.
        velocity_mps: 1σ скорости по каждой оси для обоих объектов, м/с.
        at_epoch: False — σ задана на момент сближения (TCA); True — на
            t = 0, ошибка переносится до TCA задачей двух тел.
        hard_body_m: Суммарный радиус двух объектов, м.
        samples: Число испытаний.
        seed: Зерно генератора; одно и то же до и после манёвра.
    """

    satellite_rtn_m: tuple[float, float, float] = (300.0, 300.0, 300.0)
    object_rtn_m: tuple[float, float, float] = (300.0, 300.0, 300.0)
    velocity_mps: float = 0.1
    at_epoch: bool = False
    hard_body_m: float = 20.0
    samples: int = 200_000
    seed: int = 2026

    def __post_init__(self) -> None:
        for name in ("satellite_rtn_m", "object_rtn_m"):
            value = getattr(self, name)
            if len(value) != 3:
                raise ValueError(f"{name}: нужны три σ по R, T, N")
            for item in value:
                models.finite(item, name)
        if min(self.object_rtn_m) == 0:
            raise ValueError("object_rtn_m: σ объекта должны быть больше 0")
        models.finite(self.velocity_mps, "velocity_mps")
        models.finite(self.hard_body_m, "hard_body_m")
        if self.hard_body_m == 0:
            raise ValueError("hard_body_m должен быть положительным")
        if (not isinstance(self.samples, numbers.Integral)
                or isinstance(self.samples, bool) or self.samples < 1):
            raise ValueError("samples: нужно целое число не меньше 1")


@dataclasses.dataclass(frozen=True)
class PairRisk:
    """Риск одной пары спутник–объект.

    Attributes:
        name: Имя объекта.
        nominal: Номинальное сближение (RK45).
        pc: Вероятность промаха меньше hard_body_m.
        pc_sigma: Стандартная ошибка оценки pc.
        violation: Доля испытаний с промахом меньше порога.
        hits: Испытаний с промахом меньше hard_body_m (прямой подсчёт).
    """

    name: str
    nominal: models.Approach
    pc: float
    pc_sigma: float
    violation: float
    hits: int


@dataclasses.dataclass(frozen=True)
class Risk:
    """Суммарный риск по всем парам для одной траектории спутника.

    Attributes:
        pairs: Риск по парам.
        pc: Вероятность столкновения хотя бы с одним объектом.
        pc_sigma: Стандартная ошибка оценки pc.
        violation: Доля испытаний, где нарушен порог хотя бы с одним.
        miss_m: Минимальный промах по парам для первых испытаний, м.
        samples: Число испытаний.
        hits: Испытаний со столкновением (прямой подсчёт).
    """

    pairs: tuple[PairRisk, ...]
    pc: float
    pc_sigma: float
    violation: float
    miss_m: np.ndarray
    samples: int
    hits: int


@dataclasses.dataclass(frozen=True)
class RiskReport:
    """Pc без манёвра, после выбранного манёвра и по правилу Pc.

    Attributes:
        uncertainty: Использованные ошибки.
        pc_limit: Порог допустимой Pc.
        before: Риск без манёвра.
        after: Риск после выбранного манёвра или None.
        alternative: Самый дешёвый проверенный безопасный кандидат, у
            которого Pc ниже pc_limit с запасом PC_SIGMAS ошибок, если
            выбранный манёвр так порог не проходит.
        alternative_risk: Его риск.
        tried: Сколько кандидатов проверено правилом Pc.
    """

    uncertainty: Uncertainty
    pc_limit: float
    before: Risk
    after: Risk | None
    alternative: models.Impulse | None = None
    alternative_risk: Risk | None = None
    tried: int = 0


@dataclasses.dataclass(frozen=True)
class Pair:
    """Номинальная пара для испытаний.

    key — номер потока случайных чисел объекта (индекс в каталоге): шум
    объекта не зависит от того, какие ещё пары считаются.
    """

    name: str
    satellite: models.Trajectory
    impulses: tuple[models.Impulse, ...]
    body: models.Trajectory
    nominal: models.Approach
    key: int = 0


def rtn_basis(state: np.ndarray) -> np.ndarray:
    """Оси R, T, N в ECI строками.

    Args:
        state: (6,) состояние ECI, м и м/с.

    Returns:
        (3, 3): rtn = basis @ eci, eci = rtn @ basis.
    """
    radial = state[:3] / np.linalg.norm(state[:3])
    normal = np.cross(state[:3], state[3:])
    normal = normal / np.linalg.norm(normal)
    return np.array((radial, np.cross(normal, radial), normal))


def scale_noise(state: np.ndarray, noise: np.ndarray,
                sigma_rtn_m: Sequence[float],
                sigma_mps: float) -> np.ndarray:
    """Стандартный шум → отклонения состояния в ECI.

    Args:
        state: (6,) состояние, задающее оси RTN.
        noise: (n, 6) стандартный нормальный шум.
        sigma_rtn_m: σ положения по R, T, N, м.
        sigma_mps: σ скорости по каждой оси, м/с.

    Returns:
        (n, 6) отклонения ECI, м и м/с.
    """
    basis = rtn_basis(state)
    position = (noise[:, :3] * np.asarray(sigma_rtn_m)) @ basis
    velocity = (noise[:, 3:] * sigma_mps) @ basis
    return np.hstack((position, velocity))


def transition(state: np.ndarray, dt_s: float) -> np.ndarray:
    """Матрица перехода задачи двух тел центральными разностями.

    Args:
        state: (6,) опорное состояние ECI, м и м/с.
        dt_s: Интервал, с.

    Returns:
        (6, 6) Φ: δx(dt) = Φ δx(0).
    """
    steps = np.array([FD_POSITION_M] * 3 + [FD_VELOCITY_MPS] * 3)
    probes = np.vstack((state + np.diag(steps), state - np.diag(steps)))
    moved = fleet.kepler_states(probes, np.array([dt_s]))[:, 0]
    return ((moved[:6] - moved[6:]) / (2 * steps.reshape(6, 1))).T


def carry(trajectory: models.Trajectory,
          impulses: Sequence[models.Impulse], t_s: float) -> np.ndarray:
    """Матрица переноса отклонений с t = 0 до t_s задачей двух тел.

    Матрица перехода строится вокруг номинала RK45 на каждом участке
    между импульсами; импульс одинаков для всех испытаний и отклонение
    не меняет.

    Args:
        trajectory: Номинальная траектория.
        impulses: Импульсы траектории.
        t_s: Момент, с.

    Returns:
        (6, 6) Φ: δx(t_s) = Φ δx(0).
    """
    marks = sorted(i.t_s for i in impulses if 0.0 < i.t_s < t_s)
    total = np.eye(6)
    for start, end in zip([0.0, *marks], [*marks, t_s]):
        if end > start:
            total = transition(trajectory.state_at(start, side="right"),
                               end - start) @ total
    return total


def miss_distances(relative: np.ndarray) -> np.ndarray:
    """Промах при прямолинейном относительном движении около TCA.

    Args:
        relative: (n, 6) относительные состояния, м и м/с.

    Returns:
        (n,) минимальные дистанции, м.
    """
    position, velocity = relative[:, :3], relative[:, 3:]
    speed2 = np.maximum(np.einsum("ij,ij->i", velocity, velocity), 1e-12)
    tau = -np.einsum("ij,ij->i", position, velocity) / speed2
    return np.linalg.norm(position + velocity * tau[:, None], axis=1)


def _deviations(pair: Pair, noise: np.ndarray, sigma_rtn_m: Sequence[float],
                unc: Uncertainty, *, satellite: bool) -> np.ndarray:
    """Отклонения одного объекта пары на TCA.

    Args:
        pair: Пара.
        noise: (n, 6) стандартный шум объекта.
        sigma_rtn_m: σ положения объекта по R, T, N, м.
        unc: Ошибки и режим.
        satellite: True — спутник пары, False — объект каталога.

    Returns:
        (n, 6) отклонения ECI на TCA.
    """
    track = pair.satellite if satellite else pair.body
    impulses = pair.impulses if satellite else ()
    tca = pair.nominal.t_s
    if not unc.at_epoch:
        return scale_noise(track.state_at(tca), noise, sigma_rtn_m,
                           unc.velocity_mps)
    start = scale_noise(track.state_at(0.0), noise, sigma_rtn_m,
                        unc.velocity_mps)
    return start @ carry(track, impulses, tca).T


def object_covariance(pair: Pair, unc: Uncertainty) -> np.ndarray:
    """Ковариация положения объекта каталога на TCA.

    Args:
        pair: Пара.
        unc: Ошибки и режим.

    Returns:
        (3, 3) ковариация ECI, м².
    """
    tca = pair.nominal.t_s
    if not unc.at_epoch:
        basis = rtn_basis(pair.body.state_at(tca))
        return basis.T @ np.diag(np.square(unc.object_rtn_m)) @ basis
    basis = rtn_basis(pair.body.state_at(0.0))
    initial = np.zeros((6, 6))
    initial[:3, :3] = basis.T @ np.diag(np.square(unc.object_rtn_m)) @ basis
    initial[3:, 3:] = np.eye(3) * unc.velocity_mps**2
    moved = carry(pair.body, (), tca)
    return (moved @ initial @ moved.T)[:3, :3]


def encounter_plane(relative: np.ndarray) -> np.ndarray:
    """Ортонормированный базис плоскости, перпендикулярной скорости.

    Args:
        relative: (6,) номинальное относительное состояние.

    Returns:
        (2, 3) строки — оси плоскости сближения в ECI.
    """
    along = relative[3:] / np.linalg.norm(relative[3:])
    helper = np.eye(3)[int(np.argmin(np.abs(along)))]
    first = np.cross(along, helper)
    first = first / np.linalg.norm(first)
    return np.array((first, np.cross(along, first)))


def hit_probability(miss: np.ndarray, covariance: np.ndarray,
                    radius_m: float) -> np.ndarray:
    """Вероятность попасть в круг радиуса R при гауссовом промахе.

    Точный интеграл по кругу: в главных осях ковариации (σx ≥ σy)
    P = ∫ φ((x − mx)/σx)/σx · [Φ((h − my)/σy) − Φ((−h − my)/σy)] dx,
    h = √(R² − x²); x = R sin θ, квадратура Гаусса–Лежандра по θ.

    Args:
        miss: (n, 2) средний промах в плоскости сближения, м.
        covariance: (2, 2) ковариация промаха, м².
        radius_m: Радиус круга, м.

    Returns:
        (n,) вероятности.
    """
    values, vectors = np.linalg.eigh(covariance)
    narrow, wide = np.sqrt(values)
    centered = miss @ vectors
    nodes, weights = np.polynomial.legendre.leggauss(
        GAUSS_NODES_SMALL if radius_m <= SMALL_CIRCLE * narrow
        else GAUSS_NODES)
    angle = nodes * math.pi / 2
    across = radius_m * np.sin(angle)
    half = radius_m * np.cos(angle)
    step = weights * math.pi / 2 * half
    density = np.exp(-0.5 * ((across - centered[:, 1:]) / wide)**2) / (
        wide * math.sqrt(2 * math.pi))
    low = centered[:, :1]
    band = norm.cdf((half - low) / narrow) - norm.cdf((-half - low) / narrow)
    return np.clip((density * band) @ step, 0.0, 1.0)


def verdict(risk: Risk, pc_limit: float) -> str:
    """Решение по порогу Pc с учётом статистической ошибки.

    Args:
        risk: Оценённый риск.
        pc_limit: Допустимая Pc.

    Returns:
        "pass" — ниже порога с запасом PC_SIGMAS ошибок, "fail" — выше
        с тем же запасом, "unclear" — неразличимо при этом числе
        испытаний.
    """
    margin = PC_SIGMAS * risk.pc_sigma
    if risk.pc + margin < pc_limit:
        return "pass"
    if risk.pc - margin > pc_limit:
        return "fail"
    return "unclear"


def monte_carlo(pairs: Sequence[Pair], unc: Uncertainty,
                safe_distance_m: float) -> Risk:
    """Испытания Монте-Карло по всем парам одной траектории спутника.

    Шум спутника общий для всех пар испытания: это одна и та же ошибка
    его орбиты. У спутника и у каждого объекта (по Pair.key) свой поток
    случайных чисел от общего зерна, поэтому сравнение до и после
    манёвра идёт на одинаковых числах при любом наборе пар.

    Args:
        pairs: Номинальные пары.
        unc: Ошибки и число испытаний.
        safe_distance_m: Порог безопасности, м.

    Returns:
        Суммарный и попарный риск.
    """
    sat_rng = np.random.default_rng([unc.seed, 0])
    obj_rngs = [np.random.default_rng([unc.seed, 1, p.key]) for p in pairs]
    size = len(pairs)
    hits = np.zeros(size, dtype=np.int64)
    close = np.zeros(size, dtype=np.int64)
    sums = np.zeros((size, 2))
    any_sums = np.zeros(2)
    any_hit = any_close = 0
    shown: list[np.ndarray] = []
    nominal = [p.satellite.state_at(p.nominal.t_s)
               - p.body.state_at(p.nominal.t_s) for p in pairs]
    planes = [encounter_plane(rel) for rel in nominal]
    plane_cov = [plane @ object_covariance(p, unc) @ plane.T
                 for p, plane in zip(pairs, planes)]
    for start in range(0, unc.samples, SAMPLE_CHUNK):
        count = min(SAMPLE_CHUNK, unc.samples - start)
        sat_noise = sat_rng.standard_normal((count, 6))
        worst = np.full(count, np.inf)
        survive = np.ones(count)
        for k, pair in enumerate(pairs):
            obj_noise = obj_rngs[k].standard_normal((count, 6))
            shifted = nominal[k] + _deviations(
                pair, sat_noise, unc.satellite_rtn_m, unc, satellite=True)
            chance = hit_probability(shifted[:, :3] @ planes[k].T,
                                     plane_cov[k], unc.hard_body_m)
            sums[k] += chance.sum(), (chance**2).sum()
            survive *= 1 - chance
            miss = miss_distances(shifted - _deviations(
                pair, obj_noise, unc.object_rtn_m, unc, satellite=False))
            hits[k] += int((miss < unc.hard_body_m).sum())
            close[k] += int((miss < safe_distance_m).sum())
            np.minimum(worst, miss, out=worst)
        chance = 1 - survive
        any_sums += chance.sum(), (chance**2).sum()
        any_hit += int((worst < unc.hard_body_m).sum())
        any_close += int((worst < safe_distance_m).sum())
        if sum(map(len, shown)) < HISTOGRAM_SAMPLES:
            shown.append(worst[:HISTOGRAM_SAMPLES])
    total = unc.samples
    pcs = [_mean_and_error(row, total) for row in sums]
    return Risk(
        tuple(PairRisk(p.name, p.nominal, *pc, int(c) / total, int(h))
              for p, pc, h, c in zip(pairs, pcs, hits, close)),
        *_mean_and_error(any_sums, total), any_close / total,
        np.concatenate(shown)[:HISTOGRAM_SAMPLES] if shown else np.empty(0),
        total, any_hit)


def _mean_and_error(sums: np.ndarray, total: int) -> tuple[float, float]:
    """Среднее и его стандартная ошибка по сумме и сумме квадратов.

    Args:
        sums: (2,) сумма значений и сумма квадратов.
        total: Число значений.

    Returns:
        Среднее и стандартная ошибка.
    """
    mean = float(sums[0]) / total
    spread = max(0.0, float(sums[1]) / total - mean**2)
    return mean, math.sqrt(spread / total)


def _closest(satellite: models.Trajectory, body: models.Trajectory,
             times_s: Sequence[float], safe_distance_m: float,
             numerics: models.Numerics) -> models.Approach:
    """Точное сближение в окнах вокруг известных моментов.

    Args:
        satellite: Траектория спутника.
        body: Траектория объекта.
        times_s: Известные моменты сближения, с.
        safe_distance_m: Порог, м.
        numerics: Численные параметры.

    Returns:
        Ближайшее сближение по всем окнам.
    """
    end = min(satellite.t_s[-1], body.t_s[-1])
    found = []
    for time in times_s:
        span = (max(0.0, time - TCA_WINDOW_S), min(end, time + TCA_WINDOW_S))
        found.append(find_closest_approach(
            satellite, body, safe_distance_m, span,
            numerics=numerics).closest)
    return min(found, key=lambda item: item.distance_m)


def assess(catalog: fleet.Catalog, result: fleet.FleetResult,
           uncertainty: Uncertainty = Uncertainty(), *,
           pc_limit: float = CARA_PC_LIMIT,
           max_pairs: int = MAX_PAIRS) -> RiskReport:
    """Pc без манёвра и после манёвра для результата select_maneuver.

    Если выбранный манёвр не проходит порог Pc с запасом PC_SIGMAS
    ошибок, проверяются другие допустимые кандидаты журнала в порядке Δv
    (не более MAX_ALTERNATIVES) до первого, который проходит.

    Args:
        catalog: Каталог, по которому получен result.
        result: Результат select_maneuver.
        uncertainty: Ошибки орбит и число испытаний.
        pc_limit: Допустимая Pc.
        max_pairs: Сколько ближайших объектов из таблицы учитывать.

    Returns:
        Отчёт о риске.

    Raises:
        PropagationError: Сбой распространения номинала.
    """
    base = catalog.base
    rows = [row for row in result.rows if row.index >= 0][:max_pairs]
    known = {row.index: [a.t_s for a in (row.before, row.after) if a]
             for row in rows}
    latest = max((t for times in known.values() for t in times), default=0.0)
    end = min(base.horizon_s, latest + TCA_WINDOW_S)

    def track(obj: models.SpaceObject,
              impulses: tuple[models.Impulse, ...] = ()
              ) -> models.Trajectory:
        """RK45 до последнего нужного момента.

        Args:
            obj: Объект.
            impulses: Импульсы спутника.

        Returns:
            Траектория.
        """
        stop = max([end, *(i.t_s for i in impulses)])
        return propagate(obj, base.epoch, (0.0, stop), base.forces,
                         numerics=base.numerics, impulses=impulses)

    bodies = {row.index: track(catalog.body(row.index)) for row in rows}
    nominal = track(base.satellite)

    def pairs_for(satellite: models.Trajectory,
                  impulses: tuple[models.Impulse, ...],
                  approaches: dict[int, models.Approach]) -> list[Pair]:
        """Пары с известными сближениями.

        Args:
            satellite: Траектория спутника.
            impulses: Её импульсы.
            approaches: Сближения по индексу объекта.

        Returns:
            Пары для испытаний.
        """
        return [Pair(row.name, satellite, impulses, bodies[row.index],
                      approaches[row.index], row.index)
                for row in rows if row.index in approaches]

    def risk_of(impulse: models.Impulse) -> Risk:
        """Риск кандидата: RK45 спутника и TCA в окнах.

        Args:
            impulse: Импульс ECI.

        Returns:
            Риск после манёвра.
        """
        moved = track(base.satellite, (impulse,))
        found = {row.index: _closest(moved, bodies[row.index],
                                     known[row.index], base.safe_distance_m,
                                     base.numerics) for row in rows}
        return monte_carlo(pairs_for(moved, (impulse,), found), uncertainty,
                           base.safe_distance_m)

    before = monte_carlo(
        pairs_for(nominal, (), {row.index: row.before for row in rows
                                if row.before}),
        uncertainty, base.safe_distance_m)
    if result.best is None:
        return RiskReport(uncertainty, pc_limit, before, None)
    after = risk_of(result.best)
    if verdict(after, pc_limit) == "pass":
        return RiskReport(uncertainty, pc_limit, before, after)
    others = sorted(
        (c for c in result.checks
         if c.admissible and c.impulse is not result.best),
        key=lambda c: (round(c.impulse.dv_mps, 9), c.impulse.t_s))
    tried = 0
    for check in others[:MAX_ALTERNATIVES]:
        tried += 1
        risk = risk_of(check.impulse)
        if verdict(risk, pc_limit) == "pass":
            return RiskReport(uncertainty, pc_limit, before, after,
                              check.impulse, risk, tried)
    return RiskReport(uncertainty, pc_limit, before, after, tried=tried)


def _risk_dict(risk: Risk | None) -> dict[str, Any] | None:
    """Риск для JSON без выборки промахов.

    Args:
        risk: Риск или None.

    Returns:
        Словарь или None.
    """
    if risk is None:
        return None
    return {
        "pc": risk.pc, "pc_sigma": risk.pc_sigma, "hits": risk.hits,
        "violation": risk.violation, "samples": risk.samples,
        "pairs": [{
            "name": pair.name, "nominal": dataclasses.asdict(pair.nominal),
            "pc": pair.pc, "pc_sigma": pair.pc_sigma, "hits": pair.hits,
            "violation": pair.violation,
        } for pair in risk.pairs],
    }


def to_dict(report: RiskReport) -> dict[str, Any]:
    """Отчёт о риске для экспорта JSON.

    Args:
        report: Результат assess.

    Returns:
        Словарь, сериализуемый json.dumps.
    """
    alternative = report.alternative
    return {
        "method": "monte_carlo",
        "uncertainty": dataclasses.asdict(report.uncertainty),
        "pc_limit": report.pc_limit,
        "before": _risk_dict(report.before),
        "after": _risk_dict(report.after),
        "alternative": None if alternative is None else {
            "t_s": alternative.t_s,
            "dv_eci_mps": alternative.dv_eci_mps.tolist(),
            "dv_mps": alternative.dv_mps,
            "risk": _risk_dict(report.alternative_risk),
        },
        "alternatives_tried": report.tried,
    }
