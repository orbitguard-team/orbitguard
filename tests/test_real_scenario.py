"""Сценарий на реальной орбите МКС с синтетическим обломком."""

import dataclasses
import pathlib

import pytest

from orbitguard import archive, models, real_scenario
from orbitguard.conjunction import find_closest_approach
from orbitguard.propagation import propagate

ISS_FILE = (pathlib.Path(__file__).resolve().parents[1] / "data"
            / "iss_2026-11-27.txt")


@pytest.fixture(scope="module")
def ephemeris() -> archive.Ephemeris:
    """Эфемерида МКС NASA из data/.

    Returns:
        Прочитанный файл.
    """
    return archive.read_oem(ISS_FILE)


def test_build_reproduces_designed_encounter(ephemeris):
    """Прямой RK45 со всеми силами даёт ~100 м около 3 ч."""
    setup = real_scenario.Setup()
    scenario = real_scenario.build(ephemeris, setup)
    assert scenario.synthetic and scenario.forces == real_scenario.ALL_FORCES
    assert scenario.satellite.mass_kg == ephemeris.mass_kg
    assert scenario.epoch == ephemeris.epochs[0]
    span = (0.0, scenario.horizon_s)
    tracks = [propagate(obj, scenario.epoch, span, scenario.forces,
                        numerics=scenario.numerics)
              for obj in (scenario.satellite, scenario.debris)]
    closest = find_closest_approach(
        *tracks, scenario.safe_distance_m, span,
        numerics=scenario.numerics).closest
    assert closest.t_s == pytest.approx(setup.tca_s, abs=1.0)
    assert closest.distance_m == pytest.approx(setup.miss_m, abs=1.0)
    assert closest.rel_speed_mps > 3000.0


def test_build_needs_body_parameters(ephemeris):
    """Без массы и площади МКС сценарий не строится."""
    bare = dataclasses.replace(ephemeris, mass_kg=None)
    with pytest.raises(ValueError, match="MASS"):
        real_scenario.build(bare)


def test_build_rejects_encounter_outside_horizon(ephemeris):
    """Сближение после горизонта — ошибка настройки."""
    with pytest.raises(ValueError):
        real_scenario.build(ephemeris, real_scenario.Setup(tca_s=5 * 3600.0))


def test_scenario_is_valid_model(ephemeris):
    """Сценарий проходит проверки models.Scenario с атмосферой."""
    scenario = real_scenario.build(ephemeris)
    assert isinstance(scenario, models.Scenario)
    assert scenario.debris.area_m2 == real_scenario.DEBRIS_BODY["area_m2"]
    assert "синтетический" in scenario.source
