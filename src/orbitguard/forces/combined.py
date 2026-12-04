"""Правая часть ОДУ одной функцией на скалярах math.

Те же формулы, что в accel_central, gravity, drag и third_body
(положения Луны и Солнца — ephemeris.moon_eci_m и sun_eci_m), но без
мелких массивов NumPy и повторных пересчётов эпохи: функция вызывается
миллионы раз за расчёт, и накладные расходы NumPy на векторах из трёх
чисел были основной частью времени RK45. Результат совпадает с суммой
отдельных сил до ошибок округления, это проверяет
tests/test_combined_rhs.py.
"""

import datetime
import math
from collections.abc import Callable

import numpy as np

from orbitguard import atmosphere, constants, ephemeris, models
from orbitguard.forces import drag

_SECONDS_PER_CENTURY = (constants.SECONDS_PER_DAY_S
                        * constants.DAYS_PER_JULIAN_CENTURY)
_J2_COEFF = (-1.5 * constants.J2_EARTH * constants.MU_EARTH_M3_S2
             * constants.J2_REFERENCE_RADIUS_M**2)


def _tidal(x_m: float, y_m: float, z_m: float,
           body: tuple[float, float, float],
           mu_m3ps2: float) -> tuple[float, float, float]:
    """Возмущение третьего тела, как third_body.tidal_accel_mps2.

    Args:
        x_m: Положение объекта по x, м.
        y_m: Положение объекта по y, м.
        z_m: Положение объекта по z, м.
        body: Положение тела, м.
        mu_m3ps2: Гравитационный параметр тела, м³/с².

    Returns:
        Ускорение (x, y, z), м/с².
    """
    bx_m, by_m, bz_m = body
    dx_m, dy_m, dz_m = bx_m - x_m, by_m - y_m, bz_m - z_m
    to_body = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m) ** 3
    body_r = math.sqrt(bx_m * bx_m + by_m * by_m + bz_m * bz_m) ** 3
    return (mu_m3ps2 * (dx_m / to_body - bx_m / body_r),
            mu_m3ps2 * (dy_m / to_body - by_m / body_r),
            mu_m3ps2 * (dz_m / to_body - bz_m / body_r))


def make_rhs(epoch: datetime.datetime, obj: models.SpaceObject,
             forces: models.ForceModel
             ) -> Callable[[float, np.ndarray], np.ndarray]:
    """Собирает правую часть dr/dt = v, dv/dt = a_центр + Σ a_возм.

    Args:
        epoch: Timezone-aware дата UTC для t = 0.
        obj: Объект; для сопротивления нужны mass_kg, area_m2, cd.
        forces: Включённые возмущения.

    Returns:
        Функция rhs(t_s, state) -> производная (6,).

    Raises:
        ValueError: Нет параметров объекта для сопротивления.
    """
    use_j2, use_drag = forces.j2, forces.drag
    use_moon, use_sun = forces.moon, forces.sun
    drag_factor = (-0.5 * drag.ballistic_m2pkg(obj) if use_drag else 0.0)
    density_scale = forces.density_scale
    # Берётся из drag, чтобы тесты могли отключить вращение атмосферы.
    spin = float(drag._EARTH_SPIN_RADPS[2])  # pylint: disable=protected-access
    epoch_offset_s = (epoch - ephemeris.J2000_UTC).total_seconds()
    mu_earth = constants.MU_EARTH_M3_S2

    def rhs(t_s: float, state: np.ndarray) -> np.ndarray:
        """Производная состояния.

        Args:
            t_s: Секунды от эпохи.
            state: Состояние (6,) в м и м/с.

        Returns:
            Производная (6,).

        Raises:
            PropagationError: Нулевая или нечисленная позиция.
        """
        x_m, y_m, z_m, vx, vy, vz = state.tolist()
        r_sq = x_m * x_m + y_m * y_m + z_m * z_m
        radius_m = math.sqrt(r_sq)
        if not math.isfinite(radius_m) or radius_m == 0:
            raise models.PropagationError("Invalid radius in central gravity")
        central = -(mu_earth / radius_m**2)
        ax = central * (x_m / radius_m)
        ay = central * (y_m / radius_m)
        az = central * (z_m / radius_m)
        if use_j2:
            factor = _J2_COEFF / radius_m**5
            ratio = 5.0 * z_m**2 / radius_m**2
            ax += factor * (x_m * (1.0 - ratio))
            ay += factor * (y_m * (1.0 - ratio))
            az += factor * (z_m * (3.0 - ratio))
        if use_drag:
            rho = (atmosphere.density_kgpm3(
                atmosphere.geodetic_altitude_m((x_m, y_m, z_m)))
                * density_scale)
            rx, ry = vx + spin * y_m, vy - spin * x_m
            speed = math.sqrt(rx * rx + ry * ry + vz * vz)
            scale = drag_factor * rho * speed
            ax += scale * rx
            ay += scale * ry
            az += scale * vz
        if use_moon or use_sun:
            centuries = ((epoch_offset_s + float(t_s))
                         + constants.TT_MINUS_UTC_S) / _SECONDS_PER_CENTURY
            for enabled, body, mu_body in (
                    (use_moon, ephemeris.moon_eci_m, constants.MU_MOON_M3_S2),
                    (use_sun, ephemeris.sun_eci_m, constants.MU_SUN_M3_S2)):
                if enabled:
                    tx, ty, tz = _tidal(x_m, y_m, z_m, body(centuries),
                                        mu_body)
                    ax += tx
                    ay += ty
                    az += tz
        return np.array((vx, vy, vz, ax, ay, az))

    return rhs
