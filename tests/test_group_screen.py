"""DBSCAN исключает только группы, далёкие в линейном скрининге."""

from pathlib import Path

import numpy as np

from orbitguard import catalog, models
from orbitguard.group_demo import with_demo_groups
from orbitguard.group_screen import envelopes
from orbitguard.maneuver import build_rtn_candidates

DEMO = Path(__file__).resolve().parents[1] / "catalogs" / "demo"


def test_envelope_covers_relative_motion_between_nodes():
    """Сфера не отбрасывает фрагмент, который влетает на полушаге."""
    objects = np.zeros((3, 2, 6))
    objects[:, :, 0] = 5000
    objects[0, :, 3] = -160
    track = np.zeros((2, 6))
    groups = envelopes(objects, np.arange(3), eps_km=1, half_s=30)
    assert len(groups) == 1
    group = groups[0]
    assert not group.separated(track, 30, 1000)
    track[:, 0] = -10000
    assert group.separated(track, 30, 1000)


def test_dbscan_preserves_baseline_screen_and_maneuver():
    """На демо удалённая группа отсеяна, окна и выбор совпадают."""
    cloud = with_demo_groups(catalog.load_catalog(DEMO))
    base = cloud.base
    nominal = catalog.propagate(base.satellite, base.epoch,
                                (0, base.horizon_s), base.forces)
    times = np.linspace(0.0, base.horizon_s, 241)
    tracks = np.array([[nominal.state_at(t_s) for t_s in times]])
    found, _, windows = catalog.screen(cloud, tracks, times, 101000)
    grouped, stats, grouped_windows = catalog.screen(
        cloud, tracks, times, 101000, dbscan_eps_km=600,
    )
    assert stats.groups == 2
    assert stats.group_skipped_pairs == 3
    assert grouped == found and grouped_windows == windows
    assert any(cloud.label(i).startswith("Группа около угрозы")
               for i in grouped[0])
    assert any(cloud.label(i).startswith("Активный спутник")
               for i in grouped[0])

    impulses = build_rtn_candidates(
        nominal, times_s=[0.0], magnitudes_mps=[0.1, 0.5],
        directions_rtn=[np.array([0, 1, 0]), np.array([0, -1, 0])],
    )
    ordinary = catalog.select_maneuver(cloud, candidates=impulses)
    clustered = catalog.select_maneuver(
        cloud, candidates=impulses, dbscan_eps_km=600,
    )
    assert ordinary.status is models.Status.FEASIBLE
    assert clustered.stats.group_skipped_pairs == 3
    reference = catalog.report(cloud, ordinary)
    result = catalog.report(cloud, clustered)
    reference.pop("screening")
    result.pop("screening")
    assert result == reference
