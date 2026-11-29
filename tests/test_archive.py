"""Сверка прогноза с архивной эфемеридой CCSDS OEM (orbitguard.archive)."""

import datetime
import math
import pathlib

import numpy as np
import pytest

from orbitguard import archive, models, propagation
from orbitguard.constants import EARTH_RADIUS_M, MU_EARTH_M3_S2

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"
ISS_2026 = DATA_DIR / "iss_2026-11-27.txt"
ISS_DEBOOST = DATA_DIR / "iss_2020-10-06_deboost.txt"
EPOCH = datetime.datetime(2026, 11, 27, 12, tzinfo=datetime.timezone.utc)
STEP_S = 240.0
HEADER = """CCSDS_OEM_VERS = 2.0
ORIGINATOR = TEST
META_START
OBJECT_NAME = TESTSAT
CENTER_NAME = Earth
REF_FRAME = {frame}
TIME_SYSTEM = UTC
META_STOP
COMMENT MASS=1000.0
"""


def _write_oem(path: pathlib.Path, states: np.ndarray,
               frame: str = "EME2000") -> pathlib.Path:
    """Пишет состояния в OEM с шагом STEP_S, км и км/с.

    Args:
        path: Куда записать.
        states: Состояния (N, 6), м и м/с.
        frame: Значение REF_FRAME.

    Returns:
        Путь к файлу.
    """
    lines = [HEADER.format(frame=frame)]
    for i, state in enumerate(states):
        moment = EPOCH + datetime.timedelta(seconds=i * STEP_S)
        values = " ".join(f"{x / 1000.0:.9f}" for x in state)
        lines.append(f"{moment:%Y-%m-%dT%H:%M:%S.000} {values}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _leo_states(hours: float, impulse_s: float | None = None
                ) -> np.ndarray:
    """Состояния круговой LEO по модели J2 в узлах STEP_S.

    Args:
        hours: Длина, ч.
        impulse_s: Момент импульса +0.5 м/с по скорости или None.

    Returns:
        Состояния (N, 6), м и м/с.
    """
    radius_m = EARTH_RADIUS_M + 420_000.0
    speed_mps = math.sqrt(MU_EARTH_M3_S2 / radius_m)
    tilt_rad = math.radians(51.6)
    obj = models.SpaceObject("TESTSAT", np.array([
        radius_m, 0.0, 0.0, 0.0, speed_mps * math.cos(tilt_rad),
        speed_mps * math.sin(tilt_rad)]))
    end_s = hours * 3600.0
    impulses = ()
    if impulse_s is not None:
        middle = propagation.propagate(
            obj, EPOCH, (0.0, impulse_s), models.ForceModel(j2=True))
        velocity = middle.state_at(impulse_s)[3:]
        direction = velocity / np.linalg.norm(velocity)
        impulses = (models.Impulse(impulse_s, 0.5 * direction),)
    trajectory = propagation.propagate(
        obj, EPOCH, (0.0, end_s), models.ForceModel(j2=True),
        impulses=impulses)
    return np.array([trajectory.state_at(t)
                     for t in np.arange(0.0, end_s + 1.0, STEP_S)])


def test_read_oem_converts_km_to_si_and_reads_body():
    """Файл NASA: км → м, масса, площадь и Cd из COMMENT, шаг 4 мин."""
    ephemeris = archive.read_oem(ISS_2026)
    assert ephemeris.object_name == "ISS"
    assert ephemeris.originator.startswith("NASA")
    assert ephemeris.epochs[0] == EPOCH
    assert ephemeris.states_eci[0, 0] == pytest.approx(2_622_218.894714)
    assert ephemeris.states_eci[0, 3] == pytest.approx(-6325.96887)
    assert (ephemeris.mass_kg, ephemeris.area_m2, ephemeris.cd) == (
        467759.0, 1209.7, 1.15)
    assert np.allclose(np.diff(ephemeris.t_s), STEP_S)


def test_read_oem_rejects_rotating_frame(tmp_path):
    """Земная вращающаяся система не подменяется инерциальной."""
    path = _write_oem(tmp_path / "itrf.txt", _leo_states(0.2), "ITRF")
    with pytest.raises(ValueError, match="EME2000"):
        archive.read_oem(path)


def test_read_oem_parses_nasa_event_table():
    """Таблица событий NASA: дата из дня года и Δv манёвра."""
    events = archive.read_oem(ISS_DEBOOST).events
    deboost = [e for e in events if "Deboost" in e.name]
    assert len(deboost) == 1
    assert deboost[0].epoch == datetime.datetime(
        2020, 10, 7, 8, 11, tzinfo=datetime.timezone.utc)
    assert deboost[0].dv_mps == pytest.approx(0.7)


def test_compare_own_trajectory_has_tiny_error(tmp_path):
    """Своя траектория с той же моделью сил совпадает с точностью RK45."""
    path = _write_oem(tmp_path / "own.txt", _leo_states(2.0))
    result = archive.compare(
        archive.read_oem(path), {"+J2": models.ForceModel(j2=True)},
        horizon_s=7200.0)
    case = result.cases[0]
    assert case.t_s[-1] == pytest.approx(7200.0)
    assert case.rms_m < 1.0
    assert not result.maneuvers


def test_compare_skips_drag_without_body(tmp_path):
    """Без DRAG_AREA и DRAG_COEFF набор с атмосферой пропускается."""
    path = _write_oem(tmp_path / "own.txt", _leo_states(0.5))
    result = archive.compare(archive.read_oem(path), horizon_s=1800.0)
    assert [c.label for c in result.cases] == ["центральное поле", "+J2"]


def test_detect_maneuver_finds_semi_major_axis_jump(tmp_path):
    """Импульс 0.5 м/с даёт скачок a около 0.9 км в нужный момент."""
    path = _write_oem(tmp_path / "burn.txt", _leo_states(6.0, 10_800.0))
    found = archive.detect_maneuvers(archive.read_oem(path))
    assert len(found) == 1
    assert found[0].t_s == pytest.approx(10_800.0, abs=STEP_S)
    assert found[0].da_m == pytest.approx(900.0, rel=0.1)


def test_detect_maneuver_quiet_on_real_iss_day():
    """В сутках без манёвров J2 и атмосфера не дают ложных срабатываний."""
    assert not archive.detect_maneuvers(archive.read_oem(ISS_2026))


def test_iss_one_hour_j2_beats_central_field():
    """МКС, NASA: за 1 ч с J2 ошибка < 1 км, без J2 — несколько км."""
    result = archive.compare(
        archive.read_oem(ISS_2026),
        {label: archive.FORCE_SETS[label]
         for label in ("центральное поле", "+J2")},
        horizon_s=3600.0)
    central, with_j2 = (case.error_at(3600.0) for case in result.cases)
    assert with_j2 < 1000.0 < 3000.0 < central
    assert result.cases[0].error_at(86_400.0) is None


def test_compare_flags_real_deboost_inside_window():
    """Манёвр NASA GMT 281 Deboost внутри сверки найден обоими способами."""
    ephemeris = archive.read_oem(ISS_DEBOOST)
    result = archive.compare(
        ephemeris, {"+J2": models.ForceModel(j2=True)},
        horizon_s=6 * 3600.0, start_s=16 * 3600.0)
    sources = {m.source.split(":")[0] for m in result.maneuvers}
    assert sources == {"таблица событий", "скачок средней большой полуоси"}
    jump = next(m for m in result.maneuvers if not math.isnan(m.da_m))
    assert jump.da_m < -archive.MANEUVER_DA_M


def test_compare_rejects_bad_interval():
    """Начало за концом файла и нулевой горизонт — ошибка."""
    ephemeris = archive.read_oem(ISS_2026)
    with pytest.raises(ValueError):
        archive.compare(ephemeris, horizon_s=0.0)
    with pytest.raises(ValueError):
        archive.compare(ephemeris, start_s=1e7)
