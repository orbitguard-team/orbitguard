"""Синтетические группы для демонстрации скрининга манёвров."""

import dataclasses

import numpy as np

from .catalog import Catalog


def with_demo_groups(catalog: Catalog) -> Catalog:
    """Добавляет облака около исходной угрозы и позади спутника.

    Args:
        catalog: Демо-каталог со спутником и исходной угрозой.

    Returns:
        Расширенный синтетический каталог на той же эпохе.
    """
    additions = []
    labels = {}
    first_id = int(np.max(catalog.ids)) + 1
    references = (
        (catalog.base.debris.state0, 0.0, "Группа около угрозы"),
        (catalog.base.satellite.state0, np.pi, "Удалённая группа"),
    )
    for state, phase, name in references:
        position, velocity = state.reshape(2, 3)
        axis = np.cross(position, velocity)
        axis /= np.linalg.norm(axis)
        vectors = np.array([position, velocity])
        for offset in (-3e-4, -1e-4, 2e-4):
            angle = phase + offset
            # Поворот положения и скорости в плоскости орбиты.
            turned = (np.cos(angle) * vectors
                      + np.sin(angle) * np.cross(axis, vectors))
            labels[first_id + len(additions)] = (
                f"{name} · {len(additions) + 1}"
            )
            additions.append(turned.reshape(6))
    debris = catalog.base.debris
    params = catalog.params
    if params is not None:
        params = np.vstack((params, np.tile(
            [debris.mass_kg, debris.area_m2, debris.cd], (len(additions), 1),
        )))
    return dataclasses.replace(
        catalog, name=f"{catalog.name}-groups",
        ids=np.concatenate((
            catalog.ids, np.arange(first_id, first_id + len(additions)),
        )),
        kinds=np.concatenate((
            catalog.kinds, np.zeros(len(additions), dtype=catalog.kinds.dtype),
        )),
        states=np.vstack((catalog.states, additions)),
        params=params,
        names={**catalog.names, **labels},
    )
