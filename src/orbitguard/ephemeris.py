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

import numpy as np

from orbitguard import constants, models

_ARCSEC_RAD = np.pi / (180.0 * 3600.0)
_DEG_RAD = np.pi / 180.0
_METERS_PER_KM = 1000.0
_J2000_UTC = datetime.datetime(2000, 1, 1, 12, tzinfo=datetime.timezone.utc)


def julian_centuries_tt(epoch: datetime.datetime, t_s: float) -> float:
    """Возвращает юлианские столетия TT от J2000.0.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Число юлианских столетий TT, прошедших с J2000.0.
    """
    elapsed_s = ((epoch - _J2000_UTC).total_seconds() + float(t_s)
                 + constants.TT_MINUS_UTC_S)
    return elapsed_s / (constants.SECONDS_PER_DAY_S
                        * constants.DAYS_PER_JULIAN_CENTURY)


def _ecliptic_to_eci(longitude_rad: float, latitude_rad: float,
                     distance_m: float) -> models.Array:
    """Переводит эклиптические координаты J2000 в ECI-J2000.

    Args:
        longitude_rad: Эклиптическая долгота, рад.
        latitude_rad: Эклиптическая широта, рад.
        distance_m: Расстояние от центра Земли, м.

    Returns:
        Положение (3,) в ECI-J2000, м.
    """
    cos_lat = np.cos(latitude_rad)
    ecliptic_m = distance_m * np.array([
        cos_lat * np.cos(longitude_rad),
        cos_lat * np.sin(longitude_rad),
        np.sin(latitude_rad),
    ])
    eps = constants.OBLIQUITY_J2000_RAD
    cos_eps, sin_eps = np.cos(eps), np.sin(eps)
    return np.array([
        ecliptic_m[0],
        cos_eps * ecliptic_m[1] - sin_eps * ecliptic_m[2],
        sin_eps * ecliptic_m[1] + cos_eps * ecliptic_m[2],
    ])


def sun_position_eci_m(epoch: datetime.datetime, t_s: float) -> models.Array:
    """Возвращает геоцентрическое положение Солнца в ECI-J2000, м.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Положение (3,), м.
    """
    centuries = julian_centuries_tt(epoch, t_s)
    anomaly_rad = (357.5256 + 35999.049 * centuries) * _DEG_RAD
    # Ω + ω = 282.94° — долгота перигея орбиты Земли. Добавка 0.3239°·T —
    # движение перигея относительно J2000 (Meeus: 36000.76983° − 1.39697°
    # против 35999.049°); без неё ошибка растёт на ~12″ в год от 2000 г.
    perigee_rad = (282.9400 + 0.3239 * centuries) * _DEG_RAD
    longitude_rad = (perigee_rad + anomaly_rad
                     + (6892.0 * np.sin(anomaly_rad)
                        + 72.0 * np.sin(2.0 * anomaly_rad)) * _ARCSEC_RAD)
    distance_m = (149.619 - 2.499 * np.cos(anomaly_rad)
                  - 0.021 * np.cos(2.0 * anomaly_rad)) * 1e9
    return _ecliptic_to_eci(longitude_rad, 0.0, distance_m)


def moon_position_eci_m(epoch: datetime.datetime, t_s: float) -> models.Array:
    """Возвращает геоцентрическое положение Луны в ECI-J2000, м.

    Args:
        epoch: Timezone-aware дата UTC для t_s = 0.
        t_s: Секунды от epoch.

    Returns:
        Положение (3,), м.
    """
    centuries = julian_centuries_tt(epoch, t_s)
    # Средние элементы, градусы; −1.3972·T переносит долготу к J2000.
    mean_lon_rad = (218.31617 + 481267.88088 * centuries
                    - 1.3972 * centuries) * _DEG_RAD
    l_moon = (134.96292 + 477198.86753 * centuries) * _DEG_RAD
    l_sun = (357.52543 + 35999.04944 * centuries) * _DEG_RAD
    arg_lat = (93.27283 + 483202.01873 * centuries) * _DEG_RAD
    elong = (297.85027 + 445267.11135 * centuries) * _DEG_RAD

    longitude_rad = mean_lon_rad + _ARCSEC_RAD * (
        22640 * np.sin(l_moon) + 769 * np.sin(2 * l_moon)
        - 4586 * np.sin(l_moon - 2 * elong) + 2370 * np.sin(2 * elong)
        - 668 * np.sin(l_sun) - 412 * np.sin(2 * arg_lat)
        - 212 * np.sin(2 * l_moon - 2 * elong)
        - 206 * np.sin(l_moon + l_sun - 2 * elong)
        + 192 * np.sin(l_moon + 2 * elong)
        - 165 * np.sin(l_sun - 2 * elong)
        + 148 * np.sin(l_moon - l_sun) - 125 * np.sin(elong)
        - 110 * np.sin(l_moon + l_sun)
        - 55 * np.sin(2 * arg_lat - 2 * elong)
    )
    latitude_rad = _ARCSEC_RAD * (
        18520 * np.sin(
            arg_lat + longitude_rad - mean_lon_rad
            + _ARCSEC_RAD * (412 * np.sin(2 * arg_lat)
                             + 541 * np.sin(l_sun))
        )
        - 526 * np.sin(arg_lat - 2 * elong)
        + 44 * np.sin(l_moon + arg_lat - 2 * elong)
        - 31 * np.sin(-l_moon + arg_lat - 2 * elong)
        - 25 * np.sin(-2 * l_moon + arg_lat)
        - 23 * np.sin(l_sun + arg_lat - 2 * elong)
        + 21 * np.sin(-l_moon + arg_lat)
        + 11 * np.sin(-l_sun + arg_lat - 2 * elong)
    )
    distance_m = _METERS_PER_KM * (
        385000 - 20905 * np.cos(l_moon)
        - 3699 * np.cos(2 * elong - l_moon) - 2956 * np.cos(2 * elong)
        - 570 * np.cos(2 * l_moon) + 246 * np.cos(2 * l_moon - 2 * elong)
        - 205 * np.cos(l_sun - 2 * elong)
        - 171 * np.cos(l_moon + 2 * elong)
        - 152 * np.cos(l_moon + l_sun - 2 * elong)
    )
    return _ecliptic_to_eci(longitude_rad, latitude_rad, distance_m)
