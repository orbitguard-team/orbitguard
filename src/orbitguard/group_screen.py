"""Предварительный отсев групп на сетке скрининга."""

from dataclasses import dataclass

import numpy as np

from .debris_clusters import cluster_positions


@dataclass(frozen=True)
class GroupEnvelope:
    """Движущаяся оболочка группы в единицах СИ."""

    members: np.ndarray
    center: np.ndarray
    radius_m: np.ndarray

    def separated(self, track: np.ndarray, half_s: float,
                  screen_radius_m: float) -> bool:
        """Проверяет, что вся группа вне радиуса на всех полушагах.

        Args:
            track: Состояния спутника в узлах, (T, 6).
            half_s: Половина шага линейного скрининга, с.
            screen_radius_m: Радиус индивидуального скрининга, м.

        Returns:
            True, если линейный скрининг всех членов можно пропустить.
        """
        delta = self.center - track
        distance = np.linalg.norm(delta[:, :3], axis=1)
        travel = half_s * np.linalg.norm(delta[:, 3:], axis=1)
        required = self.radius_m + travel + screen_radius_m
        # Держим небольшой запас для округления около границы.
        return bool(np.all(distance > required + 1e-9 * (1 + distance)))


def envelopes(objects: np.ndarray, debris: np.ndarray,
              eps_km: float, half_s: float) -> list[GroupEnvelope]:
    """Создаёт оболочки групп DBSCAN на протяжении всей сетки.

    Args:
        objects: Траектории объектов в СИ, (N, T, 6).
        debris: Индексы обломков, остальные объекты проверяются отдельно.
        eps_km: Радиус соседства DBSCAN в середине прогноза, км.
        half_s: Половина шага линейного скрининга, с.

    Returns:
        Оболочки групп из трёх или более фрагментов. Точки вне групп
        проверяются поштучно.
    """
    snapshot = objects[debris, objects.shape[1] // 2, :3] / 1000.0
    labels = cluster_positions(snapshot, eps_km, min_samples=3)
    groups = []
    for label in np.unique(labels[labels >= 0]):
        members = debris[labels == label]
        states = objects[members]
        center = states.mean(axis=0)
        offsets = states - center
        position = np.linalg.norm(offsets[..., :3], axis=-1)
        velocity = np.linalg.norm(offsets[..., 3:], axis=-1)
        radius = (position + half_s * velocity).max(axis=0)
        groups.append(GroupEnvelope(members, center, radius))
    return groups
