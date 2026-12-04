"""Правая часть ОДУ одной функцией на скалярах math.

Те же формулы, что в accel_central, gravity, drag, third_body и
ephemeris, но без мелких массивов NumPy и повторных пересчётов эпохи:
функция вызывается миллионы раз за расчёт, и накладные расходы NumPy на
векторах из трёх чисел были основной частью времени RK45. Результат
совпадает с поэлементной суммой сил до ошибок округления (~1e-16
относительных), это проверяет tests/test_combined_rhs.py.
"""

import datetime
import math
from collections.abc import Callable

import numpy as np

from orbitguard import atmosphere, constants, models
from orbitguard.forces import drag

_ARCSEC_RAD = math.pi / (180.0 * 3600.0)
_DEG_RAD = math.pi / 180.0
_METERS_PER_KM = 1000.0
_J2000_UTC = datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)
_SECONDS_PER_CENTURY = (constants.SECONDS_PER_DAY_S
                        * constants.DAYS_PER_JULIAN_CENTURY)
_COS_EPS = math.cos(constants.OBLIQUITY_J2000_RAD)
_SIN_EPS = math.sin(constants.OBLIQUITY_J2000_RAD)
_J2_COEFF = (-1.5 * constants.J2_EARTH * constants.MU_EARTH_M3_S2
             * constants.J2_REFERENCE_RADIUS_M**2)


def _ecliptic_to_eci(lon: float, lat: float,
                     distance_m: float) -> tuple[float, float, float]:
    """Эклиптические координаты J2000 в ECI-J2000, как в ephemeris.

    Args:
        lon: Эклиптическая долгота, рад.
        lat: Эклиптическая широта, рад.
        distance_m: Расстояние, м.

    Returns:
        Положение (x, y, z), м.
    """
    cos_lat = math.cos(lat)
    x_m = distance_m * (cos_lat * math.cos(lon))
    y_m = distance_m * (cos_lat * math.sin(lon))
    z_m = distance_m * math.sin(lat)
    return (x_m, _COS_EPS * y_m - _SIN_EPS * z_m,
            _SIN_EPS * y_m + _COS_EPS * z_m)


def sun_eci_m(centuries: float) -> tuple[float, float, float]:
    """Положение Солнца по формулам ephemeris.sun_position_eci_m.

    Args:
        centuries: Юлианские столетия TT от J2000.0.

    Returns:
        Положение (x, y, z), м.
    """
    anomaly = (357.5256 + 35999.049 * centuries) * _DEG_RAD
    perigee = (282.9400 + 0.3239 * centuries) * _DEG_RAD
    lon = (perigee + anomaly + (6892.0 * math.sin(anomaly)
                                + 72.0 * math.sin(2.0 * anomaly))
           * _ARCSEC_RAD)
    distance_m = (149.619 - 2.499 * math.cos(anomaly)
                  - 0.021 * math.cos(2.0 * anomaly)) * 1e9
    return _ecliptic_to_eci(lon, 0.0, distance_m)


def moon_eci_m(centuries: float) -> tuple[float, float, float]:
    """Положение Луны по формулам ephemeris.moon_position_eci_m.

    Args:
        centuries: Юлианские столетия TT от J2000.0.

    Returns:
        Положение (x, y, z), м.
    """
    sin, cos = math.sin, math.cos
    mean_lon = (218.31617 + 481267.88088 * centuries
                - 1.3972 * centuries) * _DEG_RAD
    l_moon = (134.96292 + 477198.86753 * centuries) * _DEG_RAD
    l_sun = (357.52543 + 35999.04944 * centuries) * _DEG_RAD
    arg_lat = (93.27283 + 483202.01873 * centuries) * _DEG_RAD
    elong = (297.85027 + 445267.11135 * centuries) * _DEG_RAD
    lon = mean_lon + _ARCSEC_RAD * (
        22640 * sin(l_moon) + 769 * sin(2 * l_moon)
        - 4586 * sin(l_moon - 2 * elong) + 2370 * sin(2 * elong)
        - 668 * sin(l_sun) - 412 * sin(2 * arg_lat)
        - 212 * sin(2 * l_moon - 2 * elong)
        - 206 * sin(l_moon + l_sun - 2 * elong)
        + 192 * sin(l_moon + 2 * elong)
        - 165 * sin(l_sun - 2 * elong)
        + 148 * sin(l_moon - l_sun) - 125 * sin(elong)
        - 110 * sin(l_moon + l_sun)
        - 55 * sin(2 * arg_lat - 2 * elong)
    )
    lat = _ARCSEC_RAD * (
        18520 * sin(arg_lat + lon - mean_lon
                    + _ARCSEC_RAD * (412 * sin(2 * arg_lat)
                                     + 541 * sin(l_sun)))
        - 526 * sin(arg_lat - 2 * elong)
        + 44 * sin(l_moon + arg_lat - 2 * elong)
        - 31 * sin(-l_moon + arg_lat - 2 * elong)
        - 25 * sin(-2 * l_moon + arg_lat)
        - 23 * sin(l_sun + arg_lat - 2 * elong)
        + 21 * sin(-l_moon + arg_lat)
        + 11 * sin(-l_sun + arg_lat - 2 * elong)
    )
    distance_m = _METERS_PER_KM * (
        385000 - 20905 * cos(l_moon)
        - 3699 * cos(2 * elong - l_moon) - 2956 * cos(2 * elong)
        - 570 * cos(2 * l_moon) + 246 * cos(2 * l_moon - 2 * elong)
        - 205 * cos(l_sun - 2 * elong)
        - 171 * cos(l_moon + 2 * elong)
        - 152 * cos(l_moon + l_sun - 2 * elong)
    )
    return _ecliptic_to_eci(lon, lat, distance_m)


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
    epoch_offset_s = (epoch - _J2000_UTC).total_seconds()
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
                    (use_moon, moon_eci_m, constants.MU_MOON_M3_S2),
                    (use_sun, sun_eci_m, constants.MU_SUN_M3_S2)):
                if enabled:
                    tx, ty, tz = _tidal(x_m, y_m, z_m, body(centuries),
                                        mu_body)
                    ax += tx
                    ay += ty
                    az += tz
        return np.array((vx, vy, vz, ax, ay, az))

    return rhs
