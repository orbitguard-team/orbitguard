"""Сопротивление атмосферы, OG-14."""

import math

import numpy as np

from orbitguard import atmosphere, constants, models

_EARTH_SPIN_RADPS = np.array([0.0, 0.0, constants.OMEGA_EARTH_RADPS])


def ballistic_m2pkg(obj: models.SpaceObject) -> float:
    """Возвращает баллистический коэффициент B = Cd·A/m, м²/кг.

    Args:
        obj: Объект с массой, площадью и коэффициентом сопротивления.

    Returns:
        Коэффициент B, м²/кг.

    Raises:
        ValueError: У объекта нет mass_kg, area_m2 или cd.
    """
    if obj.mass_kg is None or obj.area_m2 is None or obj.cd is None:
        raise ValueError(
            f"Для drag у объекта «{obj.name}» нужны mass_kg, area_m2, cd"
        )
    return obj.cd * obj.area_m2 / obj.mass_kg


def accel_drag(
    t_s: float,
    r_m: models.Array,
    v_mps: models.Array,
    ctx: models.ForceContext,
) -> models.Array:
    """Возвращает ускорение сопротивления атмосферы, м/с², в ECI-J2000.

    a = −½·ρ(h)·B·|v_rel|·v_rel, v_rel = v − ω × r: атмосфера вращается
    вместе с Землёй. Высота — над эллипсоидом WGS 84.

    Args:
        t_s: Секунды от эпохи; статическая атмосфера от них не зависит.
        r_m: Положение от центра Земли, м, форма (3,).
        v_mps: Инерциальная скорость, м/с, форма (3,).
        ctx: Контекст сил: параметры объекта и density_scale.

    Returns:
        Вектор возмущающего ускорения формы (3,) в м/с².

    Raises:
        ValueError: У объекта нет параметров для сопротивления.
        PropagationError: Нулевая или нечисленная позиция.
    """
    del t_s
    ballistic = ballistic_m2pkg(ctx.obj)
    rho_kgpm3 = (atmosphere.density_kgpm3(atmosphere.geodetic_altitude_m(r_m))
                 * ctx.forces.density_scale)
    # ω × r для ω вдоль z записан явно: np.cross медленнее на шаге RK45.
    spin_radps = _EARTH_SPIN_RADPS[2]
    v_rel_mps = np.array([
        v_mps[0] + spin_radps * r_m[1],
        v_mps[1] - spin_radps * r_m[0],
        v_mps[2],
    ])
    speed_mps = math.sqrt(float(v_rel_mps @ v_rel_mps))
    return -0.5 * rho_kgpm3 * ballistic * speed_mps * v_rel_mps
