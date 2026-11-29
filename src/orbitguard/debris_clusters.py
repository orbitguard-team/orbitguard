"""DBSCAN по положениям фрагментов в один момент времени."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree


def cluster_positions(
    positions_km: np.ndarray, eps_km: float, min_samples: int,
) -> np.ndarray:
    """Находит группы в трёхмерном пространстве.

    Args:
        positions_km: Массив положений (N, 3) в общей системе, км.
        eps_km: Радиус поиска соседей в километрах.
        min_samples: Число точек в окрестности с учётом самой точки.

    Returns:
        Номера групп с нуля и −1 для точек вне групп.
    """
    labels = np.full(len(positions_km), -1, dtype=int)
    if positions_km.shape[0] == 0:
        return labels

    neighbors = cKDTree(positions_km).query_ball_point(
        positions_km, eps_km, return_sorted=True,
    )
    core = [len(indices) >= min_samples for indices in neighbors]
    label = 0
    for index, is_core in enumerate(core):
        if not is_core or labels[index] >= 0:
            continue
        labels[index] = label
        pending = deque([index])
        while pending:
            for neighbor in neighbors[pending.popleft()]:
                if labels[neighbor] >= 0:
                    continue
                labels[neighbor] = label
                if core[neighbor]:
                    pending.append(neighbor)
        label += 1
    return labels


def bounding_sphere(
    positions_km: np.ndarray, padding_km: float,
) -> tuple[np.ndarray, float]:
    """Строит сферу вокруг всех переданных точек.

    Args:
        positions_km: Положения участников одной непустой группы, км.
        padding_km: Визуальный запас от крайней точки, км.

    Returns:
        Центр и радиус оболочки в километрах.
    """
    center = positions_km.mean(axis=0)
    radius = float(np.linalg.norm(positions_km - center, axis=1).max())
    return center, radius + padding_km
