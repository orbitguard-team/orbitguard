"""Сверка прогноза с архивной эфемеридой в формате CCSDS OEM.

Открытый архив NASA публикует эфемериду МКС (ISS.OEM_J2K_EPH): файл
CCSDS OEM 2.0, система EME2000 (J2000), время UTC, километры и км/с,
шаг 4 минуты. В строках COMMENT указаны масса, площадь и Cd для
сопротивления атмосферы и таблица событий траектории (манёвры, стыковки).

Сверка: первая точка файла (или первая после start_s) берётся как
начальное состояние, RK45 OrbitGuard считает траекторию с выбранным
набором сил, и в каждом узле архива считается расстояние между
прогнозом и архивной точкой. EME2000 совпадает с ECI-J2000 пакета, поэтому
преобразование систем не требуется.

Манёвры: архивная эфемерида — это прогноз NASA, в котором учтены
запланированные коррекции (reboost, уклонения). Если манёвр попал в
интервал сверки, ошибка после него показывает не точность модели сил, а
отсутствие импульса в нашем прогнозе. Такие интервалы отмечаются: по
таблице событий в COMMENT и по скачку средней большой полуоси.
"""

import dataclasses
import datetime
import math
import pathlib
import re
from collections.abc import Sequence

import numpy as np

from . import models
from .constants import J2_EARTH, J2_REFERENCE_RADIUS_M, MU_EARTH_M3_S2
from .propagation import propagate

UTC = datetime.timezone.utc
METERS_PER_KM = 1000.0
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86_400.0
DEFAULT_HORIZON_S = SECONDS_PER_DAY
REPORT_TIMES_S = (3600.0, 21_600.0, 86_400.0)
# Скачок средней большой полуоси, который считается манёвром, м.
# Δa ≈ 2a²vΔv/μ: для МКС 0.1 м/с дают около 190 м, а суточный
# спад от атмосферы и шум усреднения — десятки метров.
MANEUVER_DA_M = 150.0
# Шаг RK45 для сверки: узлы архива через 4 минуты, точность вывода
# обеспечивает dense output, а шаг 30 с сокращает время в 3 раза.
ARCHIVE_NUMERICS = models.Numerics(max_step_s=30.0)
_FRAMES = ("EME2000", "J2000", "GCRF", "ICRF")
_BODY_KEYS = {"MASS": "mass_kg", "DRAG_AREA": "area_m2",
              "DRAG_COEFF": "cd"}
_EVENT = re.compile(
    r"^\s*(?P<name>\S.*?)\s+(?P<day>\d{3}):(?P<hms>\d\d:\d\d:\d\d"
    r"(?:\.\d+)?)\s+(?P<dv>-?\d+(?:\.\d+)?)\s")

FORCE_SETS = {
    "центральное поле": models.ForceModel(),
    "+J2": models.ForceModel(j2=True),
    "+J2+атмосфера": models.ForceModel(j2=True, drag=True),
    "+J2+атм.+Луна+Солнце": models.ForceModel(
        j2=True, drag=True, moon=True, sun=True),
}


@dataclasses.dataclass(frozen=True)
class Event:
    """Событие траектории из таблицы COMMENT файла NASA."""
    name: str
    epoch: datetime.datetime
    dv_mps: float


@dataclasses.dataclass(frozen=True)
class Ephemeris:
    """Архивная эфемерида в СИ, ECI-J2000.

    t_s отсчитывается от первой точки; states_eci (N, 6) в м и м/с.
    """
    object_name: str
    originator: str
    creation_date: str
    epochs: tuple[datetime.datetime, ...]
    t_s: np.ndarray
    states_eci: np.ndarray
    mass_kg: float | None = None
    area_m2: float | None = None
    cd: float | None = None
    events: tuple[Event, ...] = ()


@dataclasses.dataclass(frozen=True)
class Maneuver:
    """Найденный в эфемериде манёвр: момент от эпохи и скачок a."""
    t_s: float
    da_m: float
    source: str


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """Ошибка прогноза одного набора сил в узлах архива."""
    label: str
    forces: models.ForceModel
    t_s: np.ndarray
    error_m: np.ndarray
    rms_m: float

    def error_at(self, t_s: float) -> float | None:
        """Ошибка в момент t_s линейной интерполяцией между узлами.

        Args:
            t_s: Секунды от начала сверки.

        Returns:
            Ошибка положения, м; None, если момент вне сверки.
        """
        if t_s < self.t_s[0] or t_s > self.t_s[-1] + 1e-6:
            return None
        return float(np.interp(t_s, self.t_s, self.error_m))


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Итог сверки: период, найденные манёвры и ошибки по наборам сил."""
    object_name: str
    start: datetime.datetime
    end: datetime.datetime
    horizon_s: float
    maneuvers: tuple[Maneuver, ...]
    cases: tuple[CaseResult, ...]


def _parse_utc(text: str) -> datetime.datetime:
    """Дата CCSDS вида 2026-11-27T12:00:00.000 или 2026-331T12:00:00.

    Args:
        text: Дата UTC без часового пояса.

    Returns:
        timezone-aware datetime в UTC.
    """
    text = text.strip().rstrip("Z")
    if re.match(r"^\d{4}-\d{3}T", text):
        day = datetime.datetime.strptime(text[:8], "%Y-%j")
        rest = datetime.time.fromisoformat(text[9:])
        return datetime.datetime.combine(day.date(), rest, tzinfo=UTC)
    return datetime.datetime.fromisoformat(text).replace(tzinfo=UTC)


def _parse_events(comments: Sequence[str],
                  year: int) -> tuple[Event, ...]:
    """Таблица TRAJECTORY EVENT SUMMARY из COMMENT.

    Args:
        comments: Текст строк COMMENT без самого слова COMMENT.
        year: Год для дат вида «день года:чч:мм:сс».

    Returns:
        События с датой и Δv, м/с.
    """
    events = []
    for line in comments:
        match = _EVENT.match(line)
        if match is None or match["name"].startswith("("):
            continue
        day = datetime.datetime(year, 1, 1, tzinfo=UTC)
        hms = datetime.time.fromisoformat(match["hms"])
        epoch = day + datetime.timedelta(
            days=int(match["day"]) - 1, hours=hms.hour,
            minutes=hms.minute, seconds=hms.second,
            microseconds=hms.microsecond)
        events.append(Event(match["name"].strip(), epoch,
                            float(match["dv"])))
    return tuple(events)


def _check_meta(meta: dict[str, str]) -> None:
    """Проверяет, что эфемерида в нужной системе и шкале времени.

    Args:
        meta: Пары KEY = VALUE из блока META.

    Raises:
        ValueError: Центр не Земля, система не инерциальная J2000
            или время не UTC.
    """
    if meta.get("CENTER_NAME", "EARTH").upper() != "EARTH":
        raise ValueError("OEM: нужен центр Earth")
    if meta.get("REF_FRAME", "EME2000").upper() not in _FRAMES:
        raise ValueError(f"OEM: система {meta['REF_FRAME']} не EME2000")
    if meta.get("TIME_SYSTEM", "UTC").upper() != "UTC":
        raise ValueError("OEM: шкала времени должна быть UTC")


def read_oem(path: str | pathlib.Path) -> Ephemeris:
    """Читает CCSDS OEM (KVN) с одним объектом.

    Ковариации и ускорения в строках данных пропускаются; из COMMENT
    берутся MASS, DRAG_AREA, DRAG_COEFF и таблица событий.

    Args:
        path: Путь к файлу .txt/.oem.

    Returns:
        Эфемерида в СИ, отсортированная по времени.

    Raises:
        ValueError: Нет точек, неверный центр, система или шкала времени.
        OSError: Файл не читается.
    """
    meta: dict[str, str] = {}
    comments: list[str] = []
    rows: list[tuple[datetime.datetime, list[float]]] = []
    in_covariance = False
    for raw in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("COVARIANCE_START"):
            in_covariance = True
        elif line.startswith("COVARIANCE_STOP"):
            in_covariance = False
        elif in_covariance or not line:
            continue
        elif line.startswith("COMMENT"):
            comments.append(line[len("COMMENT"):])
        elif "=" in line:
            key, value = line.split("=", 1)
            meta.setdefault(key.strip(), value.strip())
        elif line[:1].isdigit():
            parts = line.split()
            if len(parts) >= 7:
                rows.append((_parse_utc(parts[0]),
                             [float(x) for x in parts[1:7]]))
    if len(rows) < 2:
        raise ValueError("OEM: в файле меньше двух точек")
    _check_meta(meta)
    rows.sort(key=lambda row: row[0])
    epochs = tuple(row[0] for row in rows)
    body = {}
    for line in comments:
        match = re.match(r"\s*(\w+)\s*=\s*([\d.]+)\s*$", line)
        if match and match[1] in _BODY_KEYS and float(match[2]) > 0:
            body[_BODY_KEYS[match[1]]] = float(match[2])
    return Ephemeris(
        object_name=meta.get("OBJECT_NAME", pathlib.Path(path).stem),
        originator=meta.get("ORIGINATOR", ""),
        creation_date=meta.get("CREATION_DATE", ""),
        epochs=epochs,
        t_s=np.array([(e - epochs[0]).total_seconds() for e in epochs]),
        states_eci=np.array([row[1] for row in rows]) * METERS_PER_KM,
        events=_parse_events(comments, epochs[0].year),
        **body)


def semi_major_axis_m(states_eci: np.ndarray) -> np.ndarray:
    """Большая полуось по энергии с потенциалом J2.

    Оскулирующая a по формуле Кеплера у МКС колеблется на километры
    из-за J2. Энергия v²/2 + U с потенциалом центрального поля и J2
    сохраняется в поле J2, поэтому a = −μ/(2E) меняется только от
    атмосферы, старших гармоник (десятки метров) и манёвров.

    Args:
        states_eci: Состояния (N, 6), м и м/с.

    Returns:
        Большая полуось (N,), м.
    """
    r_m = np.linalg.norm(states_eci[:, :3], axis=1)
    sin_lat = states_eci[:, 2] / r_m
    legendre2 = 0.5 * (3.0 * sin_lat ** 2 - 1.0)
    potential_m2ps2 = -MU_EARTH_M3_S2 / r_m * (
        1.0 - J2_EARTH * (J2_REFERENCE_RADIUS_M / r_m) ** 2 * legendre2)
    energy_m2ps2 = (0.5 * np.sum(states_eci[:, 3:] ** 2, axis=1)
                    + potential_m2ps2)
    return -MU_EARTH_M3_S2 / (2.0 * energy_m2ps2)


def _period_s(states_eci: np.ndarray) -> float:
    """Средний кеплеровский период по оскулирующим a.

    Args:
        states_eci: Состояния (N, 6), м и м/с.

    Returns:
        Период, с.
    """
    a_m = float(np.median(semi_major_axis_m(states_eci)))
    return 2.0 * math.pi * math.sqrt(a_m ** 3 / MU_EARTH_M3_S2)


def detect_maneuvers(
    ephemeris: Ephemeris, threshold_m: float = MANEUVER_DA_M,
) -> tuple[Maneuver, ...]:
    """Манёвры: события из COMMENT с Δv > 0 и скачки большой полуоси.

    Большая полуось берётся по энергии с J2 (semi_major_axis_m) и
    усредняется за виток до и после каждого узла, чтобы погасить
    остаточные колебания. Внутри окна скачка берётся узел с
    максимальной разностью.

    Args:
        ephemeris: Архивная эфемерида.
        threshold_m: Порог скачка средней большой полуоси, м.

    Returns:
        Манёвры по времени от первой точки файла.
    """
    found = [
        Maneuver((e.epoch - ephemeris.epochs[0]).total_seconds(), math.nan,
                 f"таблица событий: {e.name}, Δv {e.dv_mps:g} м/с")
        for e in ephemeris.events
        if e.dv_mps > 0
        and ephemeris.epochs[0] <= e.epoch <= ephemeris.epochs[-1]]
    t_s, a_m = ephemeris.t_s, semi_major_axis_m(ephemeris.states_eci)
    period_s = _period_s(ephemeris.states_eci)
    jump_m = np.zeros_like(a_m)
    for i, now_s in enumerate(t_s):
        before = (t_s >= now_s - period_s) & (t_s < now_s)
        after = (t_s >= now_s) & (t_s < now_s + period_s)
        if now_s - period_s >= 0 and now_s + period_s <= t_s[-1]:
            jump_m[i] = a_m[after].mean() - a_m[before].mean()
    above = np.abs(jump_m) > threshold_m
    i = 0
    while i < len(t_s):
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t_s) and above[j + 1]:
            j += 1
        k = i + int(np.argmax(np.abs(jump_m[i:j + 1])))
        found.append(Maneuver(float(t_s[k]), float(jump_m[k]),
                              "скачок средней большой полуоси"))
        i = j + 1
    return tuple(sorted(found, key=lambda m: m.t_s))


def compare(
    ephemeris: Ephemeris,
    force_sets: dict[str, models.ForceModel] | None = None,
    *,
    horizon_s: float = DEFAULT_HORIZON_S,
    start_s: float = 0.0,
    numerics: models.Numerics = ARCHIVE_NUMERICS,
) -> Comparison:
    """Прогноз от точки архива и ошибка положения в узлах архива.

    Args:
        ephemeris: Архивная эфемерида.
        force_sets: Подпись → набор сил; по умолчанию FORCE_SETS.
            Сопротивление включается только при MASS, DRAG_AREA и
            DRAG_COEFF в файле, иначе набор пропускается.
        horizon_s: Длина сверки, с; укорачивается до конца файла и
            удлиняется до ближайшего следующего узла.
        start_s: Начало сверки от первой точки файла, с; берётся
            ближайший узел не раньше этого момента.
        numerics: Допуски RK45.

    Returns:
        Период сверки, манёвры внутри него и ошибки по наборам сил.

    Raises:
        ValueError: Неверные horizon_s или start_s.
    """
    if force_sets is None:
        force_sets = FORCE_SETS
    models.finite(horizon_s, "horizon_s")
    models.finite(start_s, "start_s")
    if horizon_s <= 0 or start_s < 0:
        raise ValueError("horizon_s > 0 и start_s >= 0")
    first = int(np.searchsorted(ephemeris.t_s, start_s - 1e-6))
    if first >= len(ephemeris.t_s) - 1:
        raise ValueError("start_s за концом файла")
    t0_s = float(ephemeris.t_s[first])
    # Последний узел — первый не раньше t0 + horizon_s, чтобы при шаге
    # файла, не кратном горизонту, ошибку на горизонте можно было
    # интерполировать.
    last = min(int(np.searchsorted(ephemeris.t_s, t0_s + horizon_s - 1e-6)),
               len(ephemeris.t_s) - 1)
    mask = np.arange(len(ephemeris.t_s))
    mask = (mask >= first) & (mask <= last)
    node_s = ephemeris.t_s[mask] - t0_s
    archive_m = ephemeris.states_eci[mask, :3]
    obj = models.SpaceObject(
        ephemeris.object_name or "object", ephemeris.states_eci[first],
        mass_kg=ephemeris.mass_kg, area_m2=ephemeris.area_m2,
        cd=ephemeris.cd)
    has_body = None not in (obj.mass_kg, obj.area_m2, obj.cd)
    cases = []
    for label, forces in force_sets.items():
        if forces.drag and not has_body:
            continue
        trajectory = propagate(
            obj, ephemeris.epochs[first], (0.0, float(node_s[-1])),
            forces, numerics=numerics)
        predicted_m = np.array(
            [trajectory.state_at(float(t))[:3] for t in node_s])
        error_m = np.linalg.norm(predicted_m - archive_m, axis=1)
        cases.append(CaseResult(label, forces, node_s, error_m,
                                float(np.sqrt(np.mean(error_m ** 2)))))
    maneuvers = tuple(
        dataclasses.replace(m, t_s=m.t_s - t0_s)
        for m in detect_maneuvers(ephemeris)
        if t0_s <= m.t_s <= t0_s + float(node_s[-1]))
    return Comparison(
        object_name=ephemeris.object_name,
        start=ephemeris.epochs[first],
        end=ephemeris.epochs[first + len(node_s) - 1],
        horizon_s=float(node_s[-1]),
        maneuvers=maneuvers,
        cases=tuple(cases))
