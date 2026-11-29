"""Генератор синтетических сценариев OG-06 (#6) и проверка их обоснования.

Сценарии строятся обратным расчётом от заданной геометрии сближения:
задаются орбита спутника, момент сближения (TCA), орбита фрагмента и вектор
промаха в плоскости, перпендикулярной относительной скорости. Геометрия в
TCA задаётся аналитически (tools/twobody_reference.py: оскулирующие
элементы), а состояния переносятся на эпоху сценария численно с полной
моделью сил FORCES: J2, атмосфера, Луна и Солнце (интегратор DOP853 с
жёсткими допусками на функциях сил OG-02). Поэтому заданное сближение
существует при включённых по умолчанию возмущениях; при их отключении
геометрия сдвинется (J2 за 3 ч — десятки километров).

Проверки генератора — численный расчёт OG-02/OG-03 (RK45 и
find_closest_approach), а не повтор обратного переноса.

Запуск из корня репозитория:
    python tools/build_scenarios.py           # записать scenarios/*.json
    python tools/build_scenarios.py --check   # сравнить с файлами
    python tools/build_scenarios.py --report  # таблица проверок

Описание и источники параметров — docs/scenarios.md.
"""

import argparse
import dataclasses
import datetime
import math
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import integrate, optimize

import twobody_reference as ref
from orbitguard import conjunction, models, propagation, scenarios
from orbitguard.forces import drag, gravity, third_body

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "scenarios"

# Допуски сравнения с численным расчётом: момент — критерий contracts.md;
# дистанция — квадратичный минимум при ошибке момента closest_time_tol_s/2
# и относительной скорости до 15 км/с даёт (v·δt)²/(2d) < 0.2 м при d≥100 м,
# остальное — запас на ошибку интегрирования (≪ 1 мм за 3 ч).
TIME_TOL_S = 0.01
DISTANCE_TOL_M = 1.0
# Совпадение файла и генератора: разные libm и порядок операций дают
# разницу в младших битах, а адаптивный шаг обратного интегрирования на
# часы может её усилить. Допуск абсолютный — 1 см (и 1 см/с),
# физически пренебрежимый по сравнению с допуском сравнения 1 м. 0.1 мм
# оказалось меньше точности RK45 (rtol 1e-10 на 7000 км ≈ 0.7 мм):
# на раннере Python 3.12 min_distance_m разошлась на 0.28 мм.
CHECK_REL_TOL = 1e-12
CHECK_ABS_TOL = 1e-2
# Шум 3e-16 во входах обратного переноса менял положение до 0,5 мм.
# Сохраняем запас для состояния на эпоху при смене платформы/libm.
CHECK_POSITION_TOL_M = 1e-2
CHECK_VELOCITY_TOL_MPS = 1e-2
# Обратный перенос DOP853: ошибка ≪ 1 мм за 3 ч, т. е. много меньше
# ошибки RK45 сценария (rtol 1e-10) и допуска DISTANCE_TOL_M.
SHIFT_RTOL = 1e-13
SHIFT_ATOL = 1e-9
# Граница смещения late_warning в полной модели сил: шаг узлов по моменту
# импульса, с. Между узлами учитывается норма разности Φ_rv соседей.
PERTURBED_BOUND_STEP_S = 10.0


# ---------------------------------------------------------------------------
# Геометрия сближения
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class OrbitShape:
    """Форма и наклонение орбиты по высотам перигея и апогея над сферой."""

    perigee_alt_m: float
    apogee_alt_m: float
    inclination_deg: float

    @property
    def sma_m(self) -> float:
        """Большая полуось, м."""
        return ref.R_EARTH_M + (self.perigee_alt_m + self.apogee_alt_m) / 2.0

    @property
    def ecc(self) -> float:
        """Эксцентриситет."""
        return (self.apogee_alt_m - self.perigee_alt_m) / (2.0 * self.sma_m)


@dataclasses.dataclass(frozen=True)
class Encounter:
    """Сближение, заданное в момент TCA относительно эпохи EPOCH.

    Attributes:
        tca_s: Момент сближения, с от EPOCH.
        debris_orbit: Орбита фрагмента.
        debris_descending: Фрагмент в TCA движется к югу (иначе к северу).
        debris_outbound: Фрагмент удаляется от перигея (истинная
            аномалия в (0, π)).
        miss_m: Дистанция в TCA, м.
        miss_angle_deg: Угол вектора промаха в плоскости, перпендикулярной
            относительной скорости, от её «радиальной» оси, град.
    """

    tca_s: float
    debris_orbit: OrbitShape
    debris_descending: bool
    debris_outbound: bool
    miss_m: float
    miss_angle_deg: float


def _plane_through_point(unit: np.ndarray, inclination_rad: float,
                         descending: bool) -> tuple[float, float]:
    """Долгота узла и аргумент широты плоскости через точку unit.

    Args:
        unit: Единичный вектор положения (3,), ECI.
        inclination_rad: Наклонение плоскости, рад.
        descending: Движение к югу в этой точке.

    Returns:
        (raan_rad, arg_latitude_rad).

    Raises:
        ValueError: Широта точки больше наклонения.
    """
    sin_u = unit[2] / math.sin(inclination_rad)
    if abs(sin_u) > 1.0:
        raise ValueError("Широта точки недостижима для этого наклонения")
    arg_lat = math.asin(sin_u)
    if descending:
        arg_lat = math.pi - arg_lat
    raan = (math.atan2(unit[1], unit[0])
            - math.atan2(math.sin(arg_lat) * math.cos(inclination_rad),
                         math.cos(arg_lat)))
    return raan, arg_lat


def _miss_offset(sat_tca: np.ndarray, debris_v_mps: np.ndarray,
                 enc: Encounter) -> np.ndarray:
    """Вектор промаха (фрагмент минус спутник) ⟂ относительной скорости.

    Args:
        sat_tca: Состояние спутника в TCA (6,).
        debris_v_mps: Скорость фрагмента в TCA (3,), м/с.
        enc: Параметры сближения.

    Returns:
        Смещение (3,), м, |смещение| = enc.miss_m.
    """
    unit = sat_tca[:3] / np.linalg.norm(sat_tca[:3])
    axis_v = sat_tca[3:] - debris_v_mps
    axis_v = axis_v / np.linalg.norm(axis_v)
    axis_r = unit - (unit @ axis_v) * axis_v
    axis_r = axis_r / np.linalg.norm(axis_r)
    angle = math.radians(enc.miss_angle_deg)
    return enc.miss_m * (math.cos(angle) * axis_r
                         + math.sin(angle) * np.cross(axis_v, axis_r))


def debris_state_at_tca(sat_tca: np.ndarray, enc: Encounter) -> np.ndarray:
    """Строит состояние фрагмента в TCA по состоянию спутника.

    Плоскость орбиты фрагмента проходит через точку спутника с заданным
    наклонением; радиус совпадает за счёт выбора истинной аномалии.
    Затем фрагмент сдвигается на вектор промаха, перпендикулярный
    относительной скорости, поэтому r_rel·v_rel = 0 в TCA точно.

    Args:
        sat_tca: Состояние спутника в TCA (6,).
        enc: Параметры сближения.

    Returns:
        Состояние фрагмента в TCA (6,), м и м/с.

    Raises:
        ValueError: Радиус спутника вне диапазона орбиты фрагмента.
    """
    orbit = enc.debris_orbit
    radius_m = float(np.linalg.norm(sat_tca[:3]))
    inclination = math.radians(orbit.inclination_deg)
    raan, arg_lat = _plane_through_point(
        sat_tca[:3] / radius_m, inclination, enc.debris_descending)
    cos_nu = (orbit.sma_m * (1.0 - orbit.ecc**2) / radius_m - 1.0) / orbit.ecc
    if abs(cos_nu) > 1.0:
        raise ValueError("Радиус спутника вне диапазона орбиты фрагмента")
    true_anomaly = math.acos(cos_nu) * (1.0 if enc.debris_outbound else -1.0)
    debris = ref.elements_to_state(orbit.sma_m, orbit.ecc, inclination,
                                   raan, arg_lat - true_anomaly,
                                   true_anomaly)
    offset = _miss_offset(sat_tca, debris[3:], enc)
    return np.concatenate([sat_tca[:3] + offset, debris[3:]])


# ---------------------------------------------------------------------------
# Сценарии
# ---------------------------------------------------------------------------

EPOCH = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
# Спутник: 6U CubeSat на МКС-подобной орбите. Элементы заданы в момент
# главного сближения MAIN_TCA_S; u = ω + ν = 55° — восходящий участок,
# широта ≈ 40° с.ш.
MAIN_TCA_S = 10_800.0
SAT_ORBIT = OrbitShape(perigee_alt_m=415e3, apogee_alt_m=425e3,
                       inclination_deg=51.64)
SAT_RAAN_DEG = 120.0
SAT_ARGP_DEG = 30.0
SAT_TRUE_ANOMALY_AT_TCA_DEG = 25.0
# Фрагменты облака с наклонением 82.6° (как у Kosmos 1408), снизившиеся
# до высот МКС; эксцентриситет и высоты — синтетические.
DEBRIS_ORBIT = OrbitShape(perigee_alt_m=405e3, apogee_alt_m=470e3,
                          inclination_deg=82.6)

MAIN_ENCOUNTER = Encounter(
    tca_s=MAIN_TCA_S, debris_orbit=DEBRIS_ORBIT, debris_descending=True,
    debris_outbound=True, miss_m=120.0, miss_angle_deg=70.0)
SAFE_ENCOUNTER = Encounter(
    tca_s=12_600.0, debris_orbit=DEBRIS_ORBIT, debris_descending=False,
    debris_outbound=False, miss_m=4_000.0, miss_angle_deg=60.0)

SAFE_DISTANCE_M = 1_000.0
HORIZON_S = 14_400.0
# Манёвр не позже чем за 30 мин до TCA: подготовка и закладка команд.
NOMINAL_LIMITS = models.ManeuverLimits(dv_max_mps=0.5, t_earliest_s=0.0,
                                       t_latest_s=MAIN_TCA_S - 1_800.0)
# Позднее предупреждение: сближение обнаружено за 15 мин до TCA, манёвр
# возможен только в первые 5 мин; dv_max и спутник те же.
LATE_LEAD_S = 900.0
LATE_LIMITS = models.ManeuverLimits(dv_max_mps=0.5, t_earliest_s=0.0,
                                    t_latest_s=300.0)
LATE_HORIZON_S = LATE_LEAD_S + 1_800.0
# Пример допустимого манёвра: +0.1 м/с вдоль орбиты (T в RTN) в t = 0,
# почти два витка до TCA.
WITNESS_T_S = 0.0
WITNESS_DV_RTN_MPS = np.array([0.0, 0.1, 0.0])
# Справочные моменты для таблицы наименьшего Δv вдоль орбиты.
REFERENCE_BURN_TIMES_S = (0.0, 5_400.0, NOMINAL_LIMITS.t_latest_s)
DV_SCAN_STEP_MPS = 0.01
NEAR_TCA_WINDOW_S = 600.0

SATELLITE_NAME = "6U CubeSat (синтетический)"
SATELLITE_PHYSICS = {"mass_kg": 10.0, "area_m2": 0.071, "cd": 2.2}
DEBRIS_PHYSICS = {"mass_kg": 0.4, "area_m2": 0.03, "cd": 2.2}
# Модель сил по умолчанию: всё, что поддерживает OG-02.
FORCES = models.ForceModel(j2=True, drag=True, moon=True, sun=True)
NUMERICS = models.Numerics()

SOURCE_COMMON = (
    "Синтетический сценарий OG-06: построен tools/build_scenarios.py "
    "обратным расчётом от заданной геометрии сближения с моделью сил "
    "J2 + атмосфера + Луна + Солнце (численный перенос на эпоху); "
    "описание и источники параметров — docs/scenarios.md. ")


_ACCELERATIONS = (("j2", gravity.accel_j2), ("drag", drag.accel_drag),
                  ("moon", third_body.accel_moon),
                  ("sun", third_body.accel_sun))


def shift_state(state: np.ndarray, physics: dict[str, float],
                from_s: float, to_s: float) -> np.ndarray:
    """Численный перенос состояния с моделью сил FORCES (вперёд и назад).

    Время отсчитывается от EPOCH. Ускорения — функции сил OG-02,
    интегратор — DOP853 с допусками SHIFT_RTOL и SHIFT_ATOL.

    Args:
        state: Состояние (6,) в момент from_s, м и м/с, ECI.
        physics: mass_kg, area_m2 и cd объекта.
        from_s: Исходный момент, с от EPOCH.
        to_s: Конечный момент, с от EPOCH.

    Returns:
        Состояние (6,) в момент to_s.

    Raises:
        ArithmeticError: Интегратор не справился.
    """
    state = np.asarray(state, dtype=float)
    if from_s == to_s:
        return state.copy()
    context = models.ForceContext(
        EPOCH, models.SpaceObject("перенос", state, **physics), FORCES)
    accelerations = tuple(accel for name, accel in _ACCELERATIONS
                          if getattr(FORCES, name))

    def rhs(t_s: float, current: np.ndarray) -> np.ndarray:
        """Правая часть ОДУ.

        Args:
            t_s: Время от EPOCH, с.
            current: Состояние (6,).

        Returns:
            Производная состояния (6,).
        """
        r_m, v_mps = current[:3], current[3:]
        accel = propagation.accel_central(t_s, r_m, v_mps, context)
        for item in accelerations:
            accel = accel + item(t_s, r_m, v_mps, context)
        return np.concatenate((v_mps, accel))

    solution = integrate.solve_ivp(rhs, (from_s, to_s), state,
                                   method="DOP853", rtol=SHIFT_RTOL,
                                   atol=SHIFT_ATOL)
    if not solution.success:
        raise ArithmeticError(solution.message)
    return solution.y[:, -1].copy()


def _body(state: np.ndarray, physics: dict[str, float]) -> models.SpaceObject:
    """Объект сценария для численного расчёта.

    Args:
        state: Начальное состояние (6,).
        physics: mass_kg, area_m2 и cd.

    Returns:
        Объект с именем-заглушкой.
    """
    return models.SpaceObject("проверка", state, **physics)


def numeric_closest(sat0: np.ndarray, deb0: np.ndarray, horizon_s: float, *,
                    epoch: datetime.datetime = EPOCH,
                    impulse: models.Impulse | None = None,
                    window: tuple[float, float] | None = None
                    ) -> models.ConjunctionResult:
    """Сближение по RK45 OG-02 и поиску OG-03 с моделью сил FORCES.

    Args:
        sat0: Состояние спутника на epoch (6,).
        deb0: Состояние фрагмента на epoch (6,).
        horizon_s: Горизонт распространения, с.
        epoch: Эпоха начальных состояний.
        impulse: Импульс спутника или None.
        window: Интервал поиска; по умолчанию весь горизонт.

    Returns:
        Результат find_closest_approach.
    """
    span = (0.0, horizon_s)
    sat = propagation.propagate(
        _body(sat0, SATELLITE_PHYSICS), epoch, span, FORCES,
        numerics=NUMERICS, impulses=() if impulse is None else (impulse,))
    deb = propagation.propagate(_body(deb0, DEBRIS_PHYSICS), epoch, span,
                                FORCES, numerics=NUMERICS)
    return conjunction.find_closest_approach(
        sat, deb, SAFE_DISTANCE_M, window or span, numerics=NUMERICS)


def satellite_state_at_epoch() -> np.ndarray:
    """Состояние спутника на EPOCH, перенесённое из MAIN_TCA_S.

    Returns:
        Состояние (6,), м и м/с, ECI.
    """
    at_tca = ref.elements_to_state(
        SAT_ORBIT.sma_m, SAT_ORBIT.ecc,
        math.radians(SAT_ORBIT.inclination_deg), math.radians(SAT_RAAN_DEG),
        math.radians(SAT_ARGP_DEG),
        math.radians(SAT_TRUE_ANOMALY_AT_TCA_DEG))
    return shift_state(at_tca, SATELLITE_PHYSICS, MAIN_TCA_S, 0.0)


def encounter_states(sat_epoch: np.ndarray, enc: Encounter
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Состояния спутника и фрагмента в TCA сближения enc.

    Args:
        sat_epoch: Состояние спутника на EPOCH (6,).
        enc: Сближение.

    Returns:
        Состояния спутника и фрагмента в TCA (6,), м и м/с.
    """
    sat_tca = shift_state(sat_epoch, SATELLITE_PHYSICS, 0.0, enc.tca_s)
    return sat_tca, debris_state_at_tca(sat_tca, enc)


def _designed(sat_tca: np.ndarray, deb_tca: np.ndarray,
              tca_s: float) -> models.Approach:
    """Заданное сближение по состояниям в TCA.

    Args:
        sat_tca: Состояние спутника в TCA (6,).
        deb_tca: Состояние фрагмента в TCA (6,).
        tca_s: Момент TCA от начала сценария, с.

    Returns:
        Момент, дистанция и относительная скорость.
    """
    rel = deb_tca - sat_tca
    return models.Approach(tca_s, float(np.linalg.norm(rel[:3])),
                           float(np.linalg.norm(rel[3:])))


@dataclasses.dataclass(frozen=True)
class Built:
    """Сценарий, ожидание и данные проверок для отчёта."""

    scenario: models.Scenario
    expected: scenarios.Expectation
    minima: tuple[models.Approach, ...]
    bound: ref.ShiftBound | None = None
    two_body_bound: ref.ShiftBound | None = None


def _scenario(name: str, epoch: datetime.datetime, horizon_s: float,
              states: tuple[np.ndarray, np.ndarray], debris_name: str,
              limits: models.ManeuverLimits,
              source: str) -> models.Scenario:
    """Собирает сценарий с общими параметрами генератора.

    Args:
        name: Имя сценария.
        epoch: Дата и время начала, UTC.
        horizon_s: Горизонт прогноза, с.
        states: Начальные состояния спутника и мусора.
        debris_name: Имя мусора.
        limits: Ограничения манёвра.
        source: Описание происхождения данных.

    Returns:
        Проверенный сценарий.
    """
    return models.Scenario(
        name=name, epoch=epoch, horizon_s=horizon_s,
        satellite=models.SpaceObject(SATELLITE_NAME, states[0],
                                     **SATELLITE_PHYSICS),
        debris=models.SpaceObject(debris_name, states[1], **DEBRIS_PHYSICS),
        safe_distance_m=SAFE_DISTANCE_M, limits=limits, forces=FORCES,
        numerics=NUMERICS, synthetic=True, source=source)


def _required_m() -> float:
    """Безопасная дистанция с запасом.

    Returns:
        Порог, м.
    """
    return SAFE_DISTANCE_M + NUMERICS.distance_margin_m


def _checked_minima(states: tuple[np.ndarray, np.ndarray], horizon_s: float,
                    designed: models.Approach,
                    epoch: datetime.datetime = EPOCH
                    ) -> tuple[models.Approach, ...]:
    """Численные минимумы; глобальный обязан совпасть с заданным.

    Args:
        states: Состояния спутника и мусора на epoch.
        horizon_s: Горизонт, с.
        designed: Заданное сближение.
        epoch: Эпоха состояний.

    Returns:
        Все локальные минимумы и границы.

    Raises:
        ArithmeticError: Глобальный минимум не совпал с заданным или
            другой минимум ближе порога.
    """
    result = numeric_closest(*states, horizon_s, epoch=epoch)
    found = result.closest
    if (abs(found.t_s - designed.t_s) > TIME_TOL_S
            or abs(found.distance_m - designed.distance_m)
            > DISTANCE_TOL_M):
        raise ArithmeticError(
            f"Численный минимум {found} не совпал с заданным {designed}")
    others = [item for item in result.all_minima
              if abs(item.t_s - found.t_s) > TIME_TOL_S]
    if any(item.distance_m < _required_m() for item in others):
        raise ArithmeticError("Есть второе опасное сближение")
    return tuple(result.all_minima)


def build_safe(sat0: np.ndarray) -> Built:
    """Сближение на 4 км — манёвр не нужен (already_safe).

    Args:
        sat0: Состояние спутника на EPOCH (6,).

    Returns:
        Сценарий safe_flyby с обоснованием.
    """
    enc = SAFE_ENCOUNTER
    sat_tca, deb_tca = encounter_states(sat0, enc)
    deb0 = shift_state(deb_tca, DEBRIS_PHYSICS, enc.tca_s, 0.0)
    found = _designed(sat_tca, deb_tca, enc.tca_s)
    minima = _checked_minima((sat0, deb0), HORIZON_S, found)
    scenario = _scenario(
        "safe_flyby", EPOCH, HORIZON_S, (sat0, deb0),
        "Фрагмент i=82.6° №2 (синтетический)", NOMINAL_LIMITS,
        SOURCE_COMMON + "6U CubeSat на МКС-подобной орбите и фрагмент на "
        "наклонении 82.6°; TCA и промах 4 км заданы конструкцией.")
    expected = scenarios.Expectation(
        status=models.Status.ALREADY_SAFE, closest=found,
        time_tol_s=TIME_TOL_S, distance_tol_m=DISTANCE_TOL_M,
        basis=(f"Без манёвра минимальная дистанция на всём горизонте "
               f"{found.distance_m:.1f} м в t = {found.t_s:.1f} с — не "
               f"меньше порога {SAFE_DISTANCE_M:.0f} м с запасом "
               f"{NUMERICS.distance_margin_m:.0f} м. Модель сил: J2, "
               f"атмосфера, Луна, Солнце. Проверено численно (RK45 и "
               f"поиск сближения): все минимумы и границы горизонта."))
    return Built(scenario, expected, minima)


def build_dangerous(sat0: np.ndarray) -> Built:
    """Сближение на 120 м через 3 ч; манёвр 0.1 м/с решает (feasible).

    Args:
        sat0: Состояние спутника на EPOCH (6,).

    Returns:
        Сценарий dangerous_feasible с примером допустимого импульса.
    """
    enc = MAIN_ENCOUNTER
    sat_tca, deb_tca = encounter_states(sat0, enc)
    deb0 = shift_state(deb_tca, DEBRIS_PHYSICS, enc.tca_s, 0.0)
    found = _designed(sat_tca, deb_tca, enc.tca_s)
    minima = _checked_minima((sat0, deb0), HORIZON_S, found)
    at_burn = shift_state(sat0, SATELLITE_PHYSICS, 0.0, WITNESS_T_S)
    impulse = models.Impulse(WITNESS_T_S,
                             ref.rtn_basis(at_burn) @ WITNESS_DV_RTN_MPS)
    witness_min = numeric_closest(sat0, deb0, HORIZON_S,
                                  impulse=impulse).closest
    scenario = _scenario(
        "dangerous_feasible", EPOCH, HORIZON_S, (sat0, deb0),
        "Фрагмент i=82.6° №1 (синтетический)", NOMINAL_LIMITS,
        SOURCE_COMMON + "6U CubeSat на МКС-подобной орбите и фрагмент на "
        "наклонении 82.6° (как облако Kosmos 1408); TCA через 3 ч, "
        "промах 120 м заданы конструкцией.")
    expected = scenarios.Expectation(
        status=models.Status.FEASIBLE, closest=found,
        time_tol_s=TIME_TOL_S, distance_tol_m=DISTANCE_TOL_M,
        basis=(f"Без манёвра сближение {found.distance_m:.1f} м в "
               f"t = {found.t_s:.1f} с — опаснее порога "
               f"{SAFE_DISTANCE_M:.0f} м. Модель сил: J2, атмосфера, Луна, "
               f"Солнце. Допустимый пример: "
               f"{WITNESS_DV_RTN_MPS[1]:.2f} м/с вдоль орбиты (T в RTN) в "
               f"t = {WITNESS_T_S:.0f} с даёт минимум "
               f"{witness_min.distance_m:.1f} м на всём горизонте "
               f"(численный расчёт RK45). Это пример, а не минимальный "
               f"Δv."),
        witness=scenarios.Witness(impulse, witness_min.distance_m))
    return Built(scenario, expected, minima)


def perturbed_shift_bound(sat_late: np.ndarray, start_s: float,
                          lead_s: float) -> ref.ShiftBound:
    """Граница |δr(TCA)| для |Δv| ≤ dv_max в окне с моделью сил FORCES.

    Та же схема, что ref.shift_bound, но в полной модели сил: в узлах
    t_b с шагом PERTURBED_BOUND_STEP_S блок Φ_rv = ∂r(TCA)/∂v(t_b)
    строится центральными разностями численного переноса shift_state.
    Максимум по направлениям — σ_max(Φ_rv) (точно для линейной части);
    между узлами добавляется наибольшая спектральная норма разности
    Φ_rv соседних узлов; нелинейная часть измеряется точным переносом
    ±dv_max вдоль худшего и осевых направлений и берётся с двукратным
    запасом.

    Args:
        sat_late: Состояние спутника на эпохе сценария (6,).
        start_s: Эпоха сценария, с от EPOCH.
        lead_s: Время от эпохи сценария до TCA, с.

    Returns:
        Численная оценка смещения и её составляющие.
    """
    limits = LATE_LIMITS
    count = max(2, int(math.ceil(
        (limits.t_latest_s - limits.t_earliest_s)
        / PERTURBED_BOUND_STEP_S)) + 1)
    burn_times = np.linspace(limits.t_earliest_s, limits.t_latest_s, count)
    tca_s = start_s + lead_s

    def at_tca(state: np.ndarray, t_b: float) -> np.ndarray:
        """Положение в TCA после переноса из t_b.

        Args:
            state: Состояние в момент t_b (6,).
            t_b: Момент от эпохи сценария, с.

        Returns:
            Положение (3,), м.
        """
        return shift_state(state, SATELLITE_PHYSICS, start_s + t_b,
                           tca_s)[:3]

    stms, nonlinear, largest = [], 0.0, 0.0
    state, previous_t = np.asarray(sat_late, dtype=float), 0.0
    for t_b in burn_times:
        state = shift_state(state, SATELLITE_PHYSICS, start_s + previous_t,
                            start_s + t_b)
        previous_t = float(t_b)
        stm = np.empty((3, 3))
        for axis in range(3):
            delta = np.zeros(6)
            delta[3 + axis] = ref.FD_STEP_MPS
            stm[:, axis] = (at_tca(state + delta, t_b)
                            - at_tca(state - delta, t_b)) / (
                                2.0 * ref.FD_STEP_MPS)
        stms.append(stm)
        nominal = at_tca(state, t_b)
        worst = np.linalg.svd(stm)[2][0]
        for direction in (worst, *np.eye(3)):
            for sign in (1.0, -1.0):
                dv = sign * limits.dv_max_mps * direction
                moved = at_tca(state + np.concatenate((np.zeros(3), dv)),
                               t_b) - nominal
                nonlinear = max(nonlinear,
                                float(np.linalg.norm(moved - stm @ dv)))
                largest = max(largest, float(np.linalg.norm(moved)))
    sigma = max(float(np.linalg.norm(stm, 2)) for stm in stms)
    between = max(float(np.linalg.norm(b - a, 2))
                  for a, b in zip(stms, stms[1:]))
    return ref.ShiftBound(
        limits.dv_max_mps * (sigma + between) + 2.0 * nonlinear,
        sigma, between, nonlinear, largest)


def build_late(sat0: np.ndarray) -> Built:
    """То же сближение, предупреждение за 15 мин — решения нет.

    Args:
        sat0: Состояние спутника на EPOCH (6,).

    Returns:
        Сценарий late_warning_no_solution с границей смещения.

    """
    enc = MAIN_ENCOUNTER
    start_s = enc.tca_s - LATE_LEAD_S
    epoch = EPOCH + datetime.timedelta(seconds=start_s)
    sat_tca, deb_tca = encounter_states(sat0, enc)
    sat_late = shift_state(sat_tca, SATELLITE_PHYSICS, enc.tca_s, start_s)
    deb_late = shift_state(deb_tca, DEBRIS_PHYSICS, enc.tca_s, start_s)
    found = _designed(sat_tca, deb_tca, LATE_LEAD_S)
    minima = _checked_minima((sat_late, deb_late), LATE_HORIZON_S, found,
                             epoch)
    two_body = ref.shift_bound(sat_late, LATE_LEAD_S, LATE_LIMITS)
    bound = perturbed_shift_bound(sat_late, start_s, LATE_LEAD_S)
    bound_m = math.ceil(bound.bound_m)
    scenario = _scenario(
        "late_warning_no_solution", epoch, LATE_HORIZON_S,
        (sat_late, deb_late), "Фрагмент i=82.6° №1 (синтетический)",
        LATE_LIMITS,
        SOURCE_COMMON + "То же сближение, что dangerous_feasible, но "
        "предупреждение получено за 15 мин до TCA; манёвр возможен только "
        "в первые 5 мин.")
    expected = scenarios.Expectation(
        status=models.Status.NO_FEASIBLE_CANDIDATE, closest=found,
        time_tol_s=TIME_TOL_S, distance_tol_m=DISTANCE_TOL_M,
        basis=("Поиск OG-04 не нашёл манёвр, выдерживающий порог с запасом. "
               "Оценка смещения в исходный TCA основана на расчётах в "
               "полной модели сил в моменты от 0 до 300 с с шагом 10 с. "
               "Запас между узлами и по нелинейной части эмпирический."),
        shift_bound_m=float(bound_m))
    return Built(scenario, expected, minima, bound=bound,
                 two_body_bound=two_body)


def min_along_track_dv(sat0: np.ndarray, deb0: np.ndarray, enc: Encounter,
                       burn_t_s: float, sign: float) -> float | None:
    """Наименьший |Δv| вдоль ±T в момент burn_t_s, дающий безопасность.

    Справочная величина для docs/scenarios.md и OG-04: одно направление и
    один момент, а не глобальный оптимум. Численный расчёт с FORCES:
    перебор по сетке DV_SCAN_STEP_MPS около TCA, уточнение методом
    Брента, округление вверх до 0.1 мм/с и проверка на всём горизонте.

    Args:
        sat0: Состояние спутника на эпоху (6,).
        deb0: Состояние фрагмента на эпоху (6,).
        enc: Сближение (используется tca_s).
        burn_t_s: Момент импульса, с.
        sign: +1 — по скорости, −1 — против.

    Returns:
        |Δv|, м/с, или None, если до dv_max решения нет.

    Raises:
        ArithmeticError: Найденный импульс не прошёл проверку горизонта.
    """
    at_burn = shift_state(sat0, SATELLITE_PHYSICS, 0.0, burn_t_s)
    direction = sign * ref.rtn_basis(at_burn)[:, 1]

    def _margin(dv_mps: float) -> float:
        """Запас дистанции у исходного сближения после импульса.

        Args:
            dv_mps: Величина импульса, м/с.

        Returns:
            Минимальная дистанция минус порог с запасом, м.
        """
        near = numeric_closest(
            sat0, deb0, enc.tca_s + NEAR_TCA_WINDOW_S,
            impulse=models.Impulse(burn_t_s, dv_mps * direction),
            window=(enc.tca_s - NEAR_TCA_WINDOW_S,
                    enc.tca_s + NEAR_TCA_WINDOW_S))
        return near.closest.distance_m - _required_m()

    grid = np.arange(0.0, NOMINAL_LIMITS.dv_max_mps + 1e-12,
                     DV_SCAN_STEP_MPS)
    for low, high in zip(grid[:-1], grid[1:]):
        if _margin(high) >= 0.0:
            found = math.ceil(
                optimize.brentq(_margin, low, high, xtol=1e-6) * 1e4) / 1e4
            full = numeric_closest(
                sat0, deb0, HORIZON_S,
                impulse=models.Impulse(burn_t_s, found * direction))
            if full.closest.distance_m < _required_m():
                raise ArithmeticError("Проверка на всём горизонте не прошла")
            return found
    return None


def build_all() -> list[Built]:
    """Строит все сценарии: безопасный, опасный, без решения.

    Returns:
        Сценарии с ожиданиями и данными проверок.
    """
    sat0 = satellite_state_at_epoch()
    return [build_safe(sat0), build_dangerous(sat0), build_late(sat0)]


# ---------------------------------------------------------------------------
# Командная строка
# ---------------------------------------------------------------------------

def _path(built: Built) -> pathlib.Path:
    """Путь к файлу сценария.

    Args:
        built: Построенный сценарий.

    Returns:
        Путь в каталоге scenarios/.
    """
    return OUT_DIR / f"{built.scenario.name}.json"


def _first_difference(stored: Any, fresh: Any, field: str = "") -> str:
    """Находит первое расхождение в JSON с путём до поля.

    Args:
        stored: Данные из файла.
        fresh: Только что построенные данные.
        field: Путь до сравниваемого значения.

    Returns:
        Описание расхождения или пустая строка при совпадении.
    """
    if isinstance(stored, dict) and isinstance(fresh, dict):
        if stored.keys() != fresh.keys():
            return f"{field or 'JSON'}: отличаются ключи"
        children = ((stored[key], fresh[key], f"{field}.{key}".lstrip("."))
                    for key in stored)
    elif isinstance(stored, list) and isinstance(fresh, list):
        if len(stored) != len(fresh):
            return f"{field}: отличаются длины списков"
        children = ((old, new, f"{field}[{index}]")
                    for index, (old, new) in enumerate(zip(stored, fresh)))
    elif isinstance(stored, float) and isinstance(fresh, float):
        tolerance = CHECK_ABS_TOL
        if ".state0[" in field:
            component = int(field.rsplit("[", 1)[1][:-1])
            tolerance = (CHECK_POSITION_TOL_M if component < 3
                         else CHECK_VELOCITY_TOL_MPS)
        if math.isclose(stored, fresh, rel_tol=CHECK_REL_TOL,
                        abs_tol=tolerance):
            return ""
        return (f"{field}: {stored:.16g} != {fresh:.16g} "
                f"(разность {abs(stored - fresh):.3g})")
    else:
        return "" if stored == fresh else f"{field}: {stored!r} != {fresh!r}"

    for old, new, path in children:
        difference = _first_difference(old, new, path)
        if difference:
            return difference
    return ""


def check(items: list[Built]) -> list[str]:
    """Сравнивает сохранённые файлы с генератором.

    Args:
        items: Результат build_all().

    Returns:
        Описания расхождений; пустой список — файлы актуальны.
    """
    problems = []
    for built in items:
        path = _path(built)
        if not path.exists():
            problems.append(f"{path.name}: файла нет")
            continue
        stored = scenarios.scenario_to_dict(
            *scenarios.load_scenario_file(path))
        fresh = scenarios.scenario_to_dict(built.scenario, built.expected)
        difference = _first_difference(stored, fresh)
        if difference:
            problems.append(f"{path.name}: {difference}")
    return problems


def _describe(built: Built) -> list[str]:
    """Строки отчёта о сценарии.

    Args:
        built: Построенный сценарий.

    Returns:
        Строки для печати.
    """
    sc, exp = built.scenario, built.expected
    lines = [
        f"== {sc.name}: {exp.status.value}",
        f"   эпоха {scenarios.format_epoch(sc.epoch)}, горизонт "
        f"{sc.horizon_s:.0f} с, окно [{sc.limits.t_earliest_s:.0f}, "
        f"{sc.limits.t_latest_s:.0f}] с, dv_max {sc.limits.dv_max_mps} м/с",
    ]
    for obj in (sc.satellite, sc.debris):
        info = ref.describe_orbit(obj.state0)
        lines.append(
            f"   {obj.name}: hp={info['perigee_alt_m'] / 1e3:.2f} км, "
            f"ha={info['apogee_alt_m'] / 1e3:.2f} км, "
            f"i={info['inclination_deg']:.3f}°, T={info['period_s']:.1f} с, "
            f"e={info['ecc']:.5f}")
    sat_tca = propagation.propagate(
        sc.satellite, sc.epoch, (0.0, sc.horizon_s), sc.forces,
        numerics=sc.numerics).state_at(exp.closest.t_s)
    info = ref.describe_orbit(sat_tca)
    lines.append(
        f"   TCA t={exp.closest.t_s:.3f} с, d={exp.closest.distance_m:.3f} м,"
        f" v_rel={exp.closest.rel_speed_mps:.1f} м/с, широта "
        f"{info['latitude_deg']:.2f}°, высота {info['altitude_m'] / 1e3:.2f} "
        f"км")
    others = sorted(item.distance_m for item in built.minima
                    if abs(item.t_s - exp.closest.t_s) > TIME_TOL_S)
    lines.append(f"   прочие минимумы и границы: ближайший {others[0]:.0f} м "
                 f"(всего {len(others)})")
    if exp.witness is not None:
        lines.append(f"   пример: t={exp.witness.impulse.t_s} с, |Δv|="
                     f"{exp.witness.impulse.dv_mps:.3f} м/с, d_min="
                     f"{exp.witness.min_distance_m:.1f} м")
    if built.bound is not None:
        bound = built.bound
        lines.append(
            f"   оценка смещения {bound.bound_m:.2f} м (σ_max="
            f"{bound.max_sigma_s:.1f} с, Δσ={bound.lipschitz_s:.3f} с, "
            f"нелинейность {bound.nonlinear_m:.2e} м, точный максимум "
            f"{bound.max_actual_shift_m:.2f} м; полная модель сил); "
            f"задача двух тел {built.two_body_bound.bound_m:.2f} м")
    return lines


def report(items: list[Built]) -> str:
    """Текстовый отчёт: орбиты, сближения, обоснование статусов.

    Args:
        items: Результат build_all().

    Returns:
        Многострочный текст для docs/scenarios.md.
    """
    lines = []
    for built in items:
        lines.extend(_describe(built))
        if built.scenario.name != "dangerous_feasible":
            continue
        lines.append("   наименьший |Δv| вдоль ±T (справочно):")
        for burn_t_s in REFERENCE_BURN_TIMES_S:
            values = [min_along_track_dv(
                built.scenario.satellite.state0,
                built.scenario.debris.state0, MAIN_ENCOUNTER, burn_t_s, sign)
                for sign in (1.0, -1.0)]
            text = ", ".join("нет" if v is None else f"{v:.4f}"
                             for v in values)
            lines.append(f"     t_b={burn_t_s:.0f} с (за "
                         f"{(MAIN_TCA_S - burn_t_s) / 60:.0f} мин): "
                         f"+T/−T = {text} м/с")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Точка входа командной строки.

    Args:
        argv: Аргументы; по умолчанию sys.argv.

    Returns:
        Код завершения: 0 — успех, 1 — файлы расходятся с генератором.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help="сравнить scenarios/*.json с генератором")
    mode.add_argument("--report", action="store_true",
                      help="вывести таблицу проверок")
    args = parser.parse_args(argv)
    items = build_all()
    if args.report:
        sys.stdout.write(report(items) + "\n")
        return 0
    if args.check:
        problems = check(items)
        for problem in problems:
            sys.stderr.write(problem + "\n")
        return 1 if problems else 0
    OUT_DIR.mkdir(exist_ok=True)
    for built in items:
        scenarios.save_scenario(built.scenario, _path(built), built.expected)
        sys.stdout.write(f"записан {_path(built).relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
