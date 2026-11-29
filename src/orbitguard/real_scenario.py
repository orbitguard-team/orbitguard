"""Сценарий уклонения на реальной орбите МКС с синтетическим обломком.

Спутник — МКС: начальное состояние, масса, площадь и Cd из выбранной
эфемериды NASA (orbitguard.archive). Обломок синтетический: его
состояние задаётся в момент сближения tca_s — на miss_m выше МКС по
радиусу, скорость МКС повёрнута вокруг радиуса на crossing_deg, — и
переносится назад к t = 0 численно с той же моделью сил (все четыре
возмущения). Поэтому при прямом расчёте RK45 сближение воспроизводится
около tca_s на дистанции около miss_m.
"""

import dataclasses
import datetime
import math

import numpy as np
from scipy import integrate

from . import archive, models
from .forces import drag, gravity, third_body
from .propagation import accel_central, propagate

ALL_FORCES = models.ForceModel(j2=True, drag=True, moon=True, sun=True)
# Синтетический фрагмент: параметры тела для сопротивления атмосферы.
DEBRIS_BODY = {"mass_kg": 20.0, "area_m2": 0.2, "cd": 2.2}
# Радиус МКС для Pc: ферма 109 м, половина — около 55 м.
ISS_HARD_BODY_M = 55.0
_ACCELERATIONS = {"j2": gravity.accel_j2, "drag": drag.accel_drag,
                  "moon": third_body.accel_moon,
                  "sun": third_body.accel_sun}
# Допуски обратного переноса DOP853 (как у генератора сценариев).
_BACK_RTOL = 1e-13
_BACK_ATOL = 1e-9


@dataclasses.dataclass(frozen=True)
class Setup:  # pylint: disable=too-many-instance-attributes
    """Параметры синтетического сближения, СИ."""
    tca_s: float = 3 * 3600.0
    miss_m: float = 100.0
    crossing_deg: float = 30.0
    horizon_s: float = 4 * 3600.0
    safe_distance_m: float = 1000.0
    dv_max_mps: float = 0.5
    t_earliest_s: float = 0.0
    t_latest_s: float = 2 * 3600.0


def _carry_back(obj: models.SpaceObject, epoch: datetime.datetime,
                forces: models.ForceModel, from_s: float) -> np.ndarray:
    """Переносит состояние объекта из from_s в t = 0 (назад по времени).

    Args:
        obj: Объект с состоянием в момент from_s.
        epoch: Эпоха t = 0, UTC.
        forces: Модель сил.
        from_s: Момент исходного состояния, с от epoch.

    Returns:
        Состояние (6,) на t = 0, м и м/с.

    Raises:
        PropagationError: Интегратор не справился.
    """
    context = models.ForceContext(epoch, obj, forces)
    active = [accel for name, accel in _ACCELERATIONS.items()
              if getattr(forces, name)]

    def derivative(t_s: float, state: np.ndarray) -> np.ndarray:
        """Производная состояния для solve_ivp.

        Args:
            t_s: Время от epoch, с.
            state: Состояние (6,).

        Returns:
            Производная (6,).
        """
        position_m, velocity_mps = state[:3], state[3:]
        total_mps2 = accel_central(t_s, position_m, velocity_mps, context)
        total_mps2 = total_mps2 + sum(
            (f(t_s, position_m, velocity_mps, context) for f in active),
            np.zeros(3))
        return np.hstack([velocity_mps, total_mps2])

    solution = integrate.solve_ivp(
        derivative, (from_s, 0.0), obj.state0, method="DOP853",
        rtol=_BACK_RTOL, atol=_BACK_ATOL)
    if not solution.success:
        raise models.PropagationError(solution.message)
    return solution.y[:, -1].copy()


def _rotate(vector: np.ndarray, axis: np.ndarray,
            angle_rad: float) -> np.ndarray:
    """Поворот вектора вокруг единичной оси (формула Родрига).

    Args:
        vector: Вектор (3,).
        axis: Единичная ось (3,).
        angle_rad: Угол, рад.

    Returns:
        Повёрнутый вектор (3,).
    """
    return (vector * math.cos(angle_rad)
            + np.cross(axis, vector) * math.sin(angle_rad)
            + axis * np.dot(axis, vector) * (1.0 - math.cos(angle_rad)))


def build(ephemeris: archive.Ephemeris, setup: Setup = Setup(), *,
          start_s: float = 0.0) -> models.Scenario:
    """Сценарий: МКС из эфемериды и синтетический обломок.

    Args:
        ephemeris: Эфемерида МКС с MASS, DRAG_AREA и DRAG_COEFF.
        setup: Момент и дистанция сближения, порог и окно манёвра.
        start_s: Начало сценария от первой точки файла, с; берётся
            ближайший узел не раньше этого момента.

    Returns:
        Сценарий со всеми силами; synthetic=True, источник указан.

    Raises:
        ValueError: В файле нет параметров тела или неверные настройки.
        PropagationError: Сбой распространения.
    """
    if None in (ephemeris.mass_kg, ephemeris.area_m2, ephemeris.cd):
        raise ValueError("В файле нет MASS, DRAG_AREA и DRAG_COEFF")
    if not 0 < setup.tca_s < setup.horizon_s:
        raise ValueError("Сближение должно быть внутри горизонта")
    index = min(int(np.searchsorted(ephemeris.t_s, start_s - 1e-6)),
                len(ephemeris.t_s) - 1)
    epoch = ephemeris.epochs[index]
    iss = models.SpaceObject(
        "МКС", ephemeris.states_eci[index], mass_kg=ephemeris.mass_kg,
        area_m2=ephemeris.area_m2, cd=ephemeris.cd)
    at_tca = propagate(iss, epoch, (0.0, setup.tca_s), ALL_FORCES,
                       numerics=models.Numerics(max_step_s=30.0)
                       ).state_at(setup.tca_s)
    radial = at_tca[:3] / np.linalg.norm(at_tca[:3])
    debris_tca = np.concatenate([
        at_tca[:3] + setup.miss_m * radial,
        _rotate(at_tca[3:], radial, math.radians(setup.crossing_deg))])
    debris0 = _carry_back(
        models.SpaceObject("обломок", debris_tca, **DEBRIS_BODY), epoch,
        ALL_FORCES, setup.tca_s)
    return models.Scenario(
        name="iss_real_orbit",
        epoch=epoch,
        horizon_s=setup.horizon_s,
        satellite=iss,
        debris=models.SpaceObject("Обломок (синтетический)", debris0,
                                  **DEBRIS_BODY),
        safe_distance_m=setup.safe_distance_m,
        limits=models.ManeuverLimits(setup.dv_max_mps, setup.t_earliest_s,
                                     setup.t_latest_s),
        forces=ALL_FORCES,
        synthetic=True,
        source=(f"МКС — эфемерида {ephemeris.originator or 'NASA'}; "
                "обломок синтетический"))
