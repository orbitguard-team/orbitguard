"""Проверки DBSCAN и сферической оболочки."""

import numpy as np

from orbitguard.debris_clusters import bounding_sphere, cluster_positions


def test_dbscan_groups_and_single_fragment():
    """DBSCAN сохраняет отдельный фрагмент вне двух групп."""
    points = np.array([
        [0, 0, 0], [0, 1, 0], [0, 2, 0],
        [10, 0, 0], [10, 1, 0], [10, 2, 0], [99, 0, 0],
    ])
    labels = cluster_positions(points, eps_km=1.1, min_samples=3)
    np.testing.assert_array_equal(labels, [0, 0, 0, 1, 1, 1, -1])


def test_dbscan_border_points_join_core_without_becoming_core():
    """Граничная точка входит в группу и не расширяет её дальше."""
    points = np.array([
        [0, 0, 0], [0, 0.1, 0], [0, -0.1, 0], [1, 0, 0], [2, 0, 0],
    ])
    labels = cluster_positions(points, eps_km=1.001, min_samples=4)
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, -1])


def test_dbscan_empty_snapshot():
    """Снимок без рассчитанных положений возвращает пустой массив."""
    labels = cluster_positions(np.empty((0, 3)), eps_km=1, min_samples=2)
    assert labels.shape == (0,)


def test_bounding_sphere_covers_members_with_padding():
    """Радиус охватывает дальнюю точку с заданным запасом."""
    points = np.array([[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 9.0, 0.0]])
    center, radius = bounding_sphere(points, padding_km=0.5)
    np.testing.assert_allclose(center, [0.0, 4.0, 0.0])
    assert radius == 5.5
