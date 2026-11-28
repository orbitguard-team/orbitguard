"""Статическая экспоненциальная атмосфера и высота над эллипсоидом WGS 84.

Таблица плотности: Vallado, «Fundamentals of Astrodynamics and
Applications», экспоненциальная модель. Плотность внутри слоя
ρ(h) = ρ0·exp(−(h − h0)/H). Солнечная активность не моделируется:
её заменяет множитель ForceModel.density_scale.
"""

import bisect
import math

import numpy as np

from orbitguard import constants, models

_METERS_PER_KM = 1000.0
# Нижняя граница слоя, км; плотность на ней, кг/м³; высота однородной
# атмосферы, км.
_TABLE = np.array([
    (0.0, 1.225, 7.249),
    (25.0, 3.899e-2, 6.349),
    (30.0, 1.774e-2, 6.682),
    (40.0, 3.972e-3, 7.554),
    (50.0, 1.057e-3, 8.382),
    (60.0, 3.206e-4, 7.714),
    (70.0, 8.770e-5, 6.549),
    (80.0, 1.905e-5, 5.799),
    (90.0, 3.396e-6, 5.382),
    (100.0, 5.297e-7, 5.877),
    (110.0, 9.661e-8, 7.263),
    (120.0, 2.438e-8, 9.473),
    (130.0, 8.484e-9, 12.636),
    (140.0, 3.845e-9, 16.149),
    (150.0, 2.070e-9, 22.523),
    (180.0, 5.464e-10, 29.740),
    (200.0, 2.789e-10, 37.105),
    (250.0, 7.248e-11, 45.546),
    (300.0, 2.418e-11, 53.628),
    (350.0, 9.518e-12, 53.298),
    (400.0, 3.725e-12, 58.515),
    (450.0, 1.585e-12, 60.828),
    (500.0, 6.967e-13, 63.822),
    (600.0, 1.454e-13, 71.835),
    (700.0, 3.614e-14, 88.667),
    (800.0, 1.170e-14, 124.64),
    (900.0, 5.245e-15, 181.05),
    (1000.0, 3.019e-15, 268.00),
])
_BASE_ALTITUDE_M = tuple(float(row[0]) * _METERS_PER_KM for row in _TABLE)
_BASE_DENSITY_KGPM3 = tuple(float(row[1]) for row in _TABLE)
_SCALE_HEIGHT_M = tuple(float(row[2]) * _METERS_PER_KM for row in _TABLE)
_GEODETIC_ITERATIONS = 4


def geodetic_altitude_m(r_eci_m: models.Array) -> float:
    """Возвращает высоту над эллипсоидом WGS 84, м.

    Эллипсоид симметричен относительно оси z, поэтому поворот Земли
    вокруг неё на высоту не влияет и расчёт ведётся прямо в ECI.

    Args:
        r_eci_m: Положение от центра Земли в ECI-J2000, м, форма (3,).

    Returns:
        Геодезическая высота, м.

    Raises:
        PropagationError: Нулевая или нечисленная позиция.
    """
    x_m, y_m, z_m = (float(value) for value in r_eci_m)
    radius_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
    if not math.isfinite(radius_m) or radius_m == 0:
        raise models.PropagationError("Invalid radius in atmosphere model")
    # Скалярный math быстрее NumPy: функция вызывается на каждом шаге RK45.
    semi_major_m = constants.EARTH_RADIUS_M
    ecc_sq = constants.EARTH_FLATTENING * (2.0 - constants.EARTH_FLATTENING)
    rho_m = math.hypot(x_m, y_m)
    # Итерация по геодезической широте; сходится до мм за 2–3 шага.
    latitude_rad = math.atan2(z_m, rho_m * (1.0 - ecc_sq))
    altitude_m = 0.0
    for _ in range(_GEODETIC_ITERATIONS):
        sin_lat = math.sin(latitude_rad)
        normal_m = semi_major_m / math.sqrt(1.0 - ecc_sq * sin_lat**2)
        if abs(latitude_rad) < math.pi / 4:
            altitude_m = rho_m / math.cos(latitude_rad) - normal_m
        else:
            altitude_m = z_m / sin_lat - normal_m * (1.0 - ecc_sq)
        latitude_rad = math.atan2(
            z_m, rho_m * (1.0 - ecc_sq * normal_m / (normal_m + altitude_m)),
        )
    return altitude_m


def density_kgpm3(altitude_m: float) -> float:
    """Возвращает плотность атмосферы по таблице Vallado, кг/м³.

    Args:
        altitude_m: Высота над эллипсоидом, м; ниже нуля берётся 0.

    Returns:
        Плотность без множителя солнечной активности, кг/м³.
    """
    altitude_m = max(float(altitude_m), 0.0)
    layer = max(bisect.bisect_right(_BASE_ALTITUDE_M, altitude_m) - 1, 0)
    return float(_BASE_DENSITY_KGPM3[layer] * math.exp(
        -(altitude_m - _BASE_ALTITUDE_M[layer]) / _SCALE_HEIGHT_M[layer]
    ))
