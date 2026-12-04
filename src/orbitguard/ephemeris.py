"""Положения Солнца и Луны низкой точности в ECI-J2000.

Формулы: Montenbruck, Gill, «Satellite Orbits», разд. 3.3.2.
Точность — порядка угловой минуты для Солнца и нескольких угловых минут
для Луны. Долготы отнесены к равноденствию J2000, затем эклиптические
координаты поворачиваются на наклон эклиптики J2000.

Шкала времени: формулы заданы в TT. Эпоха сценария — UTC, перевод
TT = UTC + constants.TT_MINUS_UTC_S (37 високосных секунд, с 2017 г.).
Для дат до 2017 г. ошибка не больше нескольких секунд, что много меньше
точности самих формул.
"""

import datetime
import math

import numpy as np

from orbitguard import constants, models

_ARCSEC_RAD = math.pi / (180.0 * 3600.0)
_DEG_RAD = math.pi / 180.0
_METERS_PER_KM = 1000.0
_COS_EPS = math.cos(constants.OBLIQUITY_J2000_RAD)
_SIN_EPS = math.sin(constants.OBLIQUITY_J2000_RAD)
J2000_UTC = datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)


def julian_centuries_tt(epoch: datetime.datetime, t_s: float) -> float:
    """Возвращает юлианские столетия TT от J2000.0.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Число юлианских столетий TT, прошедших с J2000.0.
    """
    elapsed_s = ((epoch - J2000_UTC).total_seconds() + float(t_s)
                 + constants.TT_MINUS_UTC_S)
    return elapsed_s / (constants.SECONDS_PER_DAY_S
                        * constants.DAYS_PER_JULIAN_CENTURY)


def _ecliptic_to_eci(lon: float, lat: float,
                     distance_m: float) -> tuple[float, float, float]:
    """Эклиптические координаты J2000 в ECI-J2000.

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
    """Положение Солнца на скалярах math.

    Args:
        centuries: Юлианские столетия TT от J2000.0.

    Returns:
        Положение (x, y, z), м.
    """
    anomaly = (357.5256 + 35999.049 * centuries) * _DEG_RAD
    # Ω + ω = 282.94° — долгота перигея орбиты Земли. Добавка 0.3239°·T —
    # движение перигея относительно J2000 (Meeus: 36000.76983° − 1.39697°
    # против 35999.049°); без неё ошибка растёт на ~12″ в год от 2000 г.
    perigee = (282.9400 + 0.3239 * centuries) * _DEG_RAD
    lon = (perigee + anomaly + (6892.0 * math.sin(anomaly)
                                + 72.0 * math.sin(2.0 * anomaly))
           * _ARCSEC_RAD)
    distance_m = (149.619 - 2.499 * math.cos(anomaly)
                  - 0.021 * math.cos(2.0 * anomaly)) * 1e9
    return _ecliptic_to_eci(lon, 0.0, distance_m)


def moon_eci_m(centuries: float) -> tuple[float, float, float]:
    """Положение Луны на скалярах math.

    Args:
        centuries: Юлианские столетия TT от J2000.0.

    Returns:
        Положение (x, y, z), м.
    """
    sin, cos = math.sin, math.cos
    # Средние элементы, градусы; −1.3972·T переносит долготу к J2000.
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


def sun_position_eci_m(epoch: datetime.datetime, t_s: float) -> models.Array:
    """Возвращает геоцентрическое положение Солнца в ECI-J2000, м.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Положение (3,), м.
    """
    return np.array(sun_eci_m(julian_centuries_tt(epoch, t_s)))


def moon_position_eci_m(epoch: datetime.datetime, t_s: float) -> models.Array:
    """Возвращает геоцентрическое положение Луны в ECI-J2000, м.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Положение (3,), м.
    """
    return np.array(moon_eci_m(julian_centuries_tt(epoch, t_s)))
