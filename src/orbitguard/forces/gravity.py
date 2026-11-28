"""Возмущение от сплюснутости Земли (J2), OG-13."""

import numpy as np

from orbitguard import constants, models


def accel_j2(
    t_s: float,
    r_m: models.Array,
    v_mps: models.Array,
    ctx: models.ForceContext,
) -> models.Array:
    """Возвращает ускорение J2, м/с², в ECI-J2000.

    Ось вращения Земли считается неподвижной и совпадающей с осью z
    (без прецессии и нутации), формула — docs/PHYSICS.md.

    Args:
        t_s: Секунды от эпохи; поле стационарно.
        r_m: Положение от центра Земли, м, форма (3,).
        v_mps: Скорость, м/с; J2 от неё не зависит.
        ctx: Контекст сил; не используется.

    Returns:
        Вектор возмущающего ускорения формы (3,) в м/с².

    Raises:
        PropagationError: Нулевая или нечисленная позиция.
    """
    del t_s, v_mps, ctx
    radius_m = float(np.linalg.norm(r_m))
    if not np.isfinite(radius_m) or radius_m == 0:
        raise models.PropagationError("Invalid radius in J2 gravity")
    factor = (-1.5 * constants.J2_EARTH * constants.MU_EARTH_M3_S2
              * constants.J2_REFERENCE_RADIUS_M**2 / radius_m**5)
    z_ratio_sq = 5.0 * r_m[2] ** 2 / radius_m**2
    return factor * np.array([
        r_m[0] * (1.0 - z_ratio_sq),
        r_m[1] * (1.0 - z_ratio_sq),
        r_m[2] * (3.0 - z_ratio_sq),
    ])
