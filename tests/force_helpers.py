"""Общие объекты и эпоха для тестов возмущающих сил."""

import datetime

import numpy as np

from orbitguard import constants, models

EPOCH = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
SMA_M = constants.EARTH_RADIUS_M + 400_000.0
INCLINATION_RAD = np.radians(51.6)


def circular_state(sma_m: float = SMA_M,
                   inclination_rad: float = INCLINATION_RAD) -> np.ndarray:
    """Круговая орбита с узлом на оси x.

    Args:
        sma_m: Радиус орбиты, м.
        inclination_rad: Наклонение, рад.

    Returns:
        Состояние (6,) в ECI, м и м/с.
    """
    speed_mps = np.sqrt(constants.MU_EARTH_M3_S2 / sma_m)
    return np.array([
        sma_m, 0.0, 0.0, 0.0,
        speed_mps * np.cos(inclination_rad),
        speed_mps * np.sin(inclination_rad),
    ])


def satellite(sma_m: float = SMA_M, **params: float) -> models.SpaceObject:
    """Объект на круговой орбите; по умолчанию — 6U CubeSat.

    Args:
        sma_m: Радиус орбиты, м.
        **params: Переопределение mass_kg, area_m2, cd.

    Returns:
        Объект с параметрами для сопротивления атмосферы.
    """
    body = {"mass_kg": 10.0, "area_m2": 0.071, "cd": 2.2} | params
    return models.SpaceObject("sat", circular_state(sma_m), **body)


def context(obj: models.SpaceObject,
            forces: models.ForceModel) -> models.ForceContext:
    """Контекст сил для прямого вызова функции ускорения.

    Args:
        obj: Объект.
        forces: Конфигурация сил.

    Returns:
        Контекст с общей эпохой тестов.
    """
    return models.ForceContext(EPOCH, obj, forces)
