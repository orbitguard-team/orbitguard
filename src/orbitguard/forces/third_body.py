"""Притяжение Луны и Солнца как третьих тел, OG-15."""

import numpy as np

from orbitguard import constants, ephemeris, models


def tidal_accel_mps2(r_m: models.Array, body_eci_m: models.Array,
                     mu_m3ps2: float) -> models.Array:
    """Возвращает возмущение от третьего тела в геоцентрической системе.

    a = μ_b·[(r_b − r)/|r_b − r|³ − r_b/|r_b|³]: второе слагаемое —
    ускорение самой Земли к телу, поэтому в центре Земли a = 0.

    Args:
        r_m: Положение объекта от центра Земли, м, форма (3,).
        body_eci_m: Положение тела от центра Земли, м, форма (3,).
        mu_m3ps2: Гравитационный параметр тела, м³/с².

    Returns:
        Вектор ускорения формы (3,) в м/с².
    """
    to_body_m = body_eci_m - r_m
    return mu_m3ps2 * (to_body_m / np.linalg.norm(to_body_m) ** 3
                       - body_eci_m / np.linalg.norm(body_eci_m) ** 3)


def accel_moon(
    t_s: float,
    r_m: models.Array,
    v_mps: models.Array,
    ctx: models.ForceContext,
) -> models.Array:
    """Возвращает возмущение от Луны, м/с², в ECI-J2000.

    Args:
        t_s: Секунды от ctx.epoch.
        r_m: Положение от центра Земли, м, форма (3,).
        v_mps: Скорость, м/с; сила от неё не зависит.
        ctx: Контекст сил с эпохой UTC.

    Returns:
        Вектор ускорения формы (3,) в м/с².
    """
    del v_mps
    moon_m = ephemeris.moon_position_eci_m(ctx.epoch, t_s)
    return tidal_accel_mps2(r_m, moon_m, constants.MU_MOON_M3_S2)


def accel_sun(
    t_s: float,
    r_m: models.Array,
    v_mps: models.Array,
    ctx: models.ForceContext,
) -> models.Array:
    """Возвращает возмущение от Солнца, м/с², в ECI-J2000.

    Args:
        t_s: Секунды от ctx.epoch.
        r_m: Положение от центра Земли, м, форма (3,).
        v_mps: Скорость, м/с; сила от неё не зависит.
        ctx: Контекст сил с эпохой UTC.

    Returns:
        Вектор ускорения формы (3,) в м/с².
    """
    del v_mps
    sun_m = ephemeris.sun_position_eci_m(ctx.epoch, t_s)
    return tidal_accel_mps2(r_m, sun_m, constants.MU_SUN_M3_S2)
