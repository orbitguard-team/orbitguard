"""Стационарное поле EGM96 до степени и порядка 8 в осях Земли."""

from datetime import datetime
from functools import lru_cache
from math import factorial, sqrt

import erfa
import numpy as np
from numpy.polynomial import Legendre, Polynomial

from orbitguard import constants, models

# Нормированные Cnm, Snm EGM96. См. docs/PHYSICS.md.
_COEFFICIENTS = (
    (2, 0, -0.484165371736e-03, 0.000000000000e+00),
    (2, 1, -0.186987635955e-09, 0.119528012031e-08),
    (2, 2, 0.243914352398e-05, -0.140016683654e-05),
    (3, 0, 0.957254173792e-06, 0.000000000000e+00),
    (3, 1, 0.202998882184e-05, 0.248513158716e-06),
    (3, 2, 0.904627768605e-06, -0.619025944205e-06),
    (3, 3, 0.721072657057e-06, 0.141435626958e-05),
    (4, 0, 0.539873863789e-06, 0.000000000000e+00),
    (4, 1, -0.536321616971e-06, -0.473440265853e-06),
    (4, 2, 0.350694105785e-06, 0.662671572540e-06),
    (4, 3, 0.990771803829e-06, -0.200928369177e-06),
    (4, 4, -0.188560802735e-06, 0.308853169333e-06),
    (5, 0, 0.685323475630e-07, 0.000000000000e+00),
    (5, 1, -0.621012128528e-07, -0.944226127525e-07),
    (5, 2, 0.652438297612e-06, -0.323349612668e-06),
    (5, 3, -0.451955406071e-06, -0.214847190624e-06),
    (5, 4, -0.295301647654e-06, 0.496658876769e-07),
    (5, 5, 0.174971983203e-06, -0.669384278219e-06),
    (6, 0, -0.149957994714e-06, 0.000000000000e+00),
    (6, 1, -0.760879384947e-07, 0.262890545501e-07),
    (6, 2, 0.481732442832e-07, -0.373728201347e-06),
    (6, 3, 0.571730990516e-07, 0.902694517163e-08),
    (6, 4, -0.862142660109e-07, -0.471408154267e-06),
    (6, 5, -0.267133325490e-06, -0.536488432483e-06),
    (6, 6, 0.967616121092e-08, -0.237192006935e-06),
    (7, 0, 0.909789371450e-07, 0.000000000000e+00),
    (7, 1, 0.279872910488e-06, 0.954336911867e-07),
    (7, 2, 0.329743816488e-06, 0.930667596042e-07),
    (7, 3, 0.250398657706e-06, -0.217198608738e-06),
    (7, 4, -0.275114355257e-06, -0.123800392323e-06),
    (7, 5, 0.193765507243e-08, 0.177377719872e-07),
    (7, 6, -0.358856860645e-06, 0.151789817739e-06),
    (7, 7, 0.109185148045e-08, 0.244415707993e-07),
    (8, 0, 0.496711667324e-07, 0.000000000000e+00),
    (8, 1, 0.233422047893e-07, 0.590060493411e-07),
    (8, 2, 0.802978722615e-07, 0.654175425859e-07),
    (8, 3, -0.191877757009e-07, -0.863454445021e-07),
    (8, 4, -0.244600105471e-06, 0.700233016934e-07),
    (8, 5, -0.255352403037e-07, 0.891462164788e-07),
    (8, 6, -0.657361610961e-07, 0.309238461807e-06),
    (8, 7, 0.672811580072e-07, 0.747440473633e-07),
    (8, 8, -0.124092493016e-06, 0.120533165603e-06),
)
_DEGREE = np.array([item[0] for item in _COEFFICIENTS])
_ORDER = np.array([item[1] for item in _COEFFICIENTS])
_EARTH_RATE_RADPS = 7.29211514670698e-5
_EGM96_MU = 3.986004415e14
_EGM96_RADIUS_M = 6_378_136.3


def _polynomials() -> tuple[np.ndarray, np.ndarray]:
    """Собирает коэффициенты полиномов Лежандра и их производных.

    Returns:
        Две матрицы коэффициентов, в порядке возрастания степеней.
    """
    rows = np.zeros((9, len(_COEFFICIENTS)), dtype=complex)
    for index, (degree, order, cos_coeff, sin_coeff) in enumerate(
        _COEFFICIENTS
    ):
        normalization = sqrt(
            (2 if order else 1) * (2 * degree + 1)
            * factorial(degree - order) / factorial(degree + order)
        )
        poly = Legendre.basis(degree).convert(kind=Polynomial).deriv(order)
        rows[:len(poly.coef), index] = (
            normalization * complex(cos_coeff, -sin_coeff) * poly.coef
        )
    return rows, rows[1:] * np.arange(1, 9)[:, None]


_POLY, _DERIVATIVE = _polynomials()
_POWERS = np.arange(9)
_LOWER_ORDER = np.maximum(_ORDER - 1, 0)


@lru_cache(maxsize=128)
def _frame(epoch: datetime) -> tuple[np.ndarray, float]:
    """Готовит небесное вращение и угол Земли на начало прогноза.

    Args:
        epoch: Эпоха в UTC.

    Returns:
        Матрица J2000 → CIRS и угол вращения в радианах.
    """
    second = epoch.second + epoch.microsecond / 1e6
    utc = erfa.dtf2d(
        "UTC", epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute,
        second,
    )
    tt = erfa.taitt(*erfa.utctai(*utc))
    bias, _, _ = erfa.bp00(2451545.0, 0.0)
    # Без оперативных поправок EOP приближаем UT1 шкалой UTC.
    return erfa.c2i06a(*tt) @ bias.T, float(erfa.era00(*utc))


def _earth_fixed_acceleration(r_m: models.Array) -> models.Array:
    """Возвращает вклад гармоник 2–8 в осях Земли.

    Args:
        r_m: Вектор положения в метрах.

    Returns:
        Ускорение неоднородной части поля, м/с².
    """
    radius = float(np.linalg.norm(r_m))
    direction = r_m / radius
    x, y, z = direction
    powers = complex(x, y) ** _POWERS
    z_powers = z ** _POWERS
    coefficients = z_powers @ _POLY
    slopes = z_powers[:-1] @ _DERIVATIVE
    values = (coefficients * powers[_ORDER]).real
    azimuth_gradient = coefficients * _ORDER * powers[_LOWER_ORDER]
    gradient = np.array([
        azimuth_gradient.real,
        -azimuth_gradient.imag,
        (slopes * powers[_ORDER]).real,
    ])
    scale = (_EGM96_MU / radius**2
             * (_EGM96_RADIUS_M / radius) ** _DEGREE)
    radial = (direction @ gradient + (_DEGREE + 1) * values) @ scale
    return gradient @ scale - radial * direction


def accel_egm96(
    t_s: float, r_m: models.Array, v_mps: models.Array,
    ctx: models.ForceContext,
) -> models.Array:
    """Возвращает поправку к центральному ускорению для EGM96 8×8.

    Args:
        t_s: Секунды от эпохи.
        r_m: Положение в ECI-J2000, м.
        v_mps: Скорость, м/с; поле от неё не зависит.
        ctx: Контекст с эпохой в UTC.

    Returns:
        Вектор поправки в ECI-J2000, м/с².
    """
    del v_mps
    inertial, angle0 = _frame(ctx.epoch)
    angle = angle0 + _EARTH_RATE_RADPS * t_s
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    rotation = np.array([
        [cos_angle, sin_angle, 0],
        [-sin_angle, cos_angle, 0],
        [0, 0, 1],
    ]) @ inertial
    # propagate уже добавил центральный член с константой WGS84.
    central_delta = ((constants.MU_EARTH_M3_S2 - _EGM96_MU) * r_m
                     / np.linalg.norm(r_m)**3)
    return rotation.T @ _earth_fixed_acceleration(rotation @ r_m) + (
        central_delta
    )
