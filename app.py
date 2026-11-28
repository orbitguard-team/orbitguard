"""Интерфейс расчёта сближений и импульсных манёвров OrbitGuard."""

import json
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from orbitguard import catalog as fleet
from orbitguard import models
from orbitguard.constants import EARTH_RADIUS_M
from orbitguard.maneuver import build_rtn_candidates, search_maneuver
from orbitguard.metrics import export_result_json, summarize
from orbitguard.propagation import propagate
from orbitguard.scenarios import load_scenario, scenario_paths


SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
CATALOG_PATH = Path(__file__).resolve().parent / "catalogs" / "demo"
KIND_LABELS = {
    "debris": "обломок", "satellite": "спутник", "rocket_body": "ступень",
}
SCENARIO_LABELS = {
    "safe_flyby": "Безопасный пролёт",
    "dangerous_feasible": "Опасное сближение",
    "late_warning_no_solution": "Позднее предупреждение",
}
# Пока достаточно небольшой воспроизводимой сетки вдоль орбиты.
TIME_SAMPLES = 3
BUDGET_FRACTIONS = np.array([0.2, 0.5, 1.0])
DIRECTIONS_RTN = ([0, 1, 0], [0, -1, 0])
METERS_PER_KM = 1000

# Оформление 3D-сцены. Значения ниже только для картинки и в расчёт не входят.
LAND_MASK = Path(__file__).resolve().parent / "assets" / "earth_land_2deg.txt"
SECONDS_PER_DAY = 86_400
JD_UNIX_EPOCH = 2_440_587.5  # юлианская дата 1970-01-01T00:00Z
JD_J2000 = 2_451_545.0
OBLIQUITY_DEG = 23.439_291  # наклон эклиптики J2000
MOON_RADIUS_KM = 1_737.4
MOON_PERIOD_DAYS = 27.32  # сидерический месяц
# Земля: океан, мелководье, суша, пустыня, лёд.
EARTH_COLORS = (
    (0.0, "#0a2a66"), (0.42, "#1f6fb2"), (0.5, "#2f6b34"),
    (0.75, "#b39a62"), (0.9, "#dfe6ee"), (1.0, "#ffffff"),
)
MOON_COLORS = ((0.0, "#6b6b6b"), (1.0, "#d9d9d9"))
# Условная модель спутника: корпус и две панели, км (масштаб увеличен).
SATELLITE_BODY_KM = 200.0
SATELLITE_PANEL_KM = (700.0, 220.0)
# Ниже этой касательной скорости ориентация по орбите не определена, м/с.
SATELLITE_MIN_SPEED_MPS = 1e-6


@dataclass(frozen=True)
class Run:
    """Сохраняет данные одного запуска для диаграмм, метрик и экспорта."""

    scenario: models.Scenario
    result: models.ManeuverResult
    candidates: tuple[models.Impulse, ...]
    elapsed_s: float
    debris: models.Trajectory | None
    before: models.Trajectory | None
    after: models.Trajectory | None


def calculate(scenario: models.Scenario) -> Run:
    """Рассчитывает результат и траектории для отображения.

    Args:
        scenario: Исходные состояния и параметры расчёта в СИ.

    Returns:
        Результат запуска, траектории, кандидаты и длительность.
    """
    start = perf_counter()
    span = (0.0, scenario.horizon_s)

    def track(
        obj: models.SpaceObject, impulses: tuple[models.Impulse, ...] = (),
    ) -> models.Trajectory:
        """Распространяет объект на общей шкале времени сценария.

        Args:
            obj: Объект с исходным состоянием в СИ.
            impulses: Импульсы спутника, не более одного.

        Returns:
            Траектория объекта в ECI-J2000.
        """
        return propagate(
            obj, scenario.epoch, span, scenario.forces,
            numerics=scenario.numerics, impulses=impulses,
        )

    limits = scenario.limits
    candidates = ()
    try:
        # Базовая траектория нужна для перевода направлений RTN в ECI.
        before = track(scenario.satellite)
    except models.PropagationError as exc:
        result = models.ManeuverResult(
            models.Status.PROPAGATION_FAILED, None, None, None,
            forces=scenario.forces, message=f"Сбой распространения: {exc}",
        )
        return Run(
            scenario, result, candidates, perf_counter() - start,
            None, None, None,
        )

    if limits.dv_max_mps > 0:
        times = np.unique(np.linspace(
            limits.t_earliest_s, limits.t_latest_s, TIME_SAMPLES,
        ))
        candidates = build_rtn_candidates(
            before, times_s=times.tolist(),
            magnitudes_mps=(limits.dv_max_mps * BUDGET_FRACTIONS).tolist(),
            directions_rtn=DIRECTIONS_RTN,
        )
    result = search_maneuver(scenario, candidates=candidates)
    if result.before is None:
        return Run(
            scenario, result, candidates, perf_counter() - start,
            None, None, None,
        )

    debris = track(scenario.debris)
    after = track(scenario.satellite, (result.best,)) if result.best else None
    return Run(
        scenario, result, candidates, perf_counter() - start,
        debris, before, after,
    )


def _add_path(
    figure: go.Figure, trajectory: models.Trajectory, name: str, color: str,
) -> None:
    """Рисует траекторию в километрах.

    Args:
        figure: Пространственный график.
        trajectory: Траектория в СИ.
        name: Название ряда.
        color: Цвет линии.
    """
    x, y, z = (trajectory.states[:, :3] / METERS_PER_KM).T
    figure.add_scatter3d(
        x=x, y=y, z=z, mode="lines", name=name, line={"color": color},
    )


def _add_marker(
    figure: go.Figure, trajectory: models.Trajectory, time_s: float,
    name: str, color: str,
) -> None:
    """Рисует точку на траектории в момент расчётного события.

    Args:
        figure: Пространственный график.
        trajectory: Траектория в СИ.
        time_s: Момент события в секундах от эпохи.
        name: Название маркера.
        color: Цвет маркера.
    """
    x, y, z = trajectory.state_at(time_s)[:3] / METERS_PER_KM
    figure.add_scatter3d(
        x=[x], y=[y], z=[z], mode="markers", name=name,
        text=[f"t = {time_s:.3f} с"], marker={"color": color, "size": 6},
        hovertemplate="%{text}<extra>%{fullData.name}</extra>",
    )


def _distance_figure(
    run: Run, before: models.ConjunctionResult,
    after: models.ConjunctionResult | None,
) -> go.Figure:
    """Рисует крупный план минимумов и порога в метрах.

    Args:
        run: Траектории и настройки одного запуска.
        before: Результат сближения без манёвра.
        after: Результат после манёвра, если он найден.

    Returns:
        График расстояния с подписанными минимумами.
    """
    closest = before.closest
    other = after.closest if after is not None else closest
    threshold = run.scenario.safe_distance_m
    scale = max(threshold, closest.distance_m, other.distance_m)
    speed = max(closest.rel_speed_mps, other.rel_speed_mps, 1.0)
    horizon = run.scenario.horizon_s
    padding = min(horizon / 2, 5 * scale / speed)
    times = np.linspace(
        max(0.0, min(closest.t_s, other.t_s) - padding),
        min(horizon, max(closest.t_s, other.t_s) + padding),
        401,
    )
    figure = go.Figure()
    series = [(run.before, closest, "Без манёвра", "#1565c0")]
    if after is not None:
        series.append((run.after, other, "С манёвром", "#00835d"))
    for track, minimum, label, color in series:
        samples = np.union1d(times, [minimum.t_s])
        distances = [
            np.linalg.norm(track.state_at(t)[:3] - run.debris.state_at(t)[:3])
            for t in samples
        ]
        figure.add_scatter(
            x=samples - closest.t_s, y=distances, mode="lines", name=label,
            line={"color": color, "width": 3},
            hovertemplate="%{x:.3f} с · %{y:.2f} м<extra></extra>",
        )
        figure.add_scatter(
            x=[minimum.t_s - closest.t_s], y=[minimum.distance_m],
            mode="markers+text", name=f"Минимум · {label.lower()}",
            text=[f"{minimum.distance_m:.2f} м"], textposition="top center",
            textfont={"color": color}, marker={"color": color, "size": 10},
            showlegend=False, hovertemplate="%{text}<extra></extra>",
        )
    figure.add_hline(
        y=threshold, line_dash="dash", line_color="#45556c",
        annotation_text=f"Порог {threshold:g} м",
    )
    figure.update_layout(
        xaxis_title=(
            f"Секунды относительно исходного сближения ({closest.t_s:g} с)"
        ),
        yaxis={"title": "Расстояние между объектами, м",
               "range": [0, 2.6 * scale]},
        legend={"orientation": "h"}, height=425,
        margin={"l": 5, "r": 16, "t": 20, "b": 10},
    )
    return figure


def _encounter_scene(run: Run, closest: models.Approach) -> go.Figure:
    """Строит 3D крупным планом в один момент для всех объектов.

    Args:
        run: Рассчитанные траектории.
        closest: Минимум без манёвра, задающий момент сравнения.

    Returns:
        Фигура в километрах с началом координат в позиции мусора.
    """
    time_s = closest.t_s
    origin = run.debris.state_at(time_s)[:3]
    paths = [
        (run.debris, "Мусор", "#ce6600"),
        (run.before, "Спутник без манёвра", "#1565c0"),
    ]
    if run.after is not None:
        paths.append((run.after, "Спутник с манёвром", "#00835d"))
    positions = [
        (track.state_at(time_s)[:3] - origin) / METERS_PER_KM
        for track, _, _ in paths
    ]
    scale_km = max(0.001, *(np.linalg.norm(point) for point in positions))
    padding = min(
        run.scenario.horizon_s / 2,
        METERS_PER_KM * scale_km / max(closest.rel_speed_mps, 1.0),
    )
    times = np.linspace(
        max(0.0, time_s - padding),
        min(run.scenario.horizon_s, time_s + padding), 161,
    )
    figure = go.Figure()
    for (track, label, color), point in zip(paths, positions):
        states = np.array([track.state_at(t)[:3] for t in times])
        x, y, z = ((states - origin) / METERS_PER_KM).T
        figure.add_scatter3d(
            x=x, y=y, z=z, mode="lines", name=label, legendgroup=label,
            line={"color": color, "width": 6}, hoverinfo="skip",
        )
        figure.add_scatter3d(
            x=[point[0]], y=[point[1]], z=[point[2]], mode="markers",
            name=label, legendgroup=label, showlegend=False,
            marker={"size": 6, "color": color},
            hovertemplate=f"{label} · t = {time_s:.3f} с<extra></extra>",
        )
        if track is not run.debris:
            figure.add_scatter3d(
                x=[0, point[0]], y=[0, point[1]], z=[0, point[2]],
                mode="lines", name=label, legendgroup=label, showlegend=False,
                line={"color": color, "dash": "dot", "width": 4},
                hovertemplate=(
                    f"{label} · {np.linalg.norm(point):.3f} км"
                    "<extra></extra>"
                ),
            )
    camera = {"projection": {"type": "orthographic"}}
    if len(positions) == 3:
        normal = np.cross(positions[1], positions[2])
        length = np.linalg.norm(normal)
        if length > 1e-12:
            camera["eye"] = dict(zip(("x", "y", "z"), 2 * normal / length))
    figure.update_layout(
        height=480, legend={"orientation": "h"},
        margin={"l": 0, "r": 0, "t": 12, "b": 0},
        scene={
            "xaxis_title": "ΔX, км", "yaxis_title": "ΔY, км",
            "zaxis_title": "ΔZ, км", "aspectmode": "data", "camera": camera,
        },
    )
    return figure


def _show_minima(
    before: models.ConjunctionResult, after: models.ConjunctionResult | None,
    horizon_s: float,
) -> None:
    """Показывает минимумы двух вариантов с их собственными моментами.

    Args:
        before: Сближения без манёвра.
        after: Сближения после манёвра, если он найден.
        horizon_s: Конец интервала расчёта, с.
    """
    rows = []
    for label, result in (("Без манёвра", before), ("С манёвром", after)):
        if result is None:
            continue
        for item in result.all_minima:
            if 0 < item.t_s < horizon_s or item == result.closest:
                rows.append({
                    "Вариант": label,
                    "Время от начала, с": f"{item.t_s:.2f}",
                    "Расстояние, м": f"{item.distance_m:.2f}",
                    "Отметка": (
                        "Наименьшая дистанция" if item == result.closest else ""
                    ),
                })
    st.table(rows)


def _julian_date(epoch: datetime) -> float:
    """Переводит момент UTC в юлианскую дату.

    Args:
        epoch: Момент с часовым поясом UTC.

    Returns:
        Юлианская дата в сутках.
    """
    return epoch.timestamp() / SECONDS_PER_DAY + JD_UNIX_EPOCH


def _sphere(
    radius_km: float, center_km: np.ndarray, rotation_rad: float = 0.0,
    steps: tuple[int, int] = (91, 181),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Строит сетку сферы по широте и долготе.

    Args:
        radius_km: Радиус сферы, км.
        center_km: Центр сферы в ECI, км.
        rotation_rad: Поворот нулевого меридиана вокруг оси Z, рад.
        steps: Число узлов по широте (от +90°) и долготе (от −180°).

    Returns:
        Координаты X, Y, Z узлов, их широта и долгота в радианах.
    """
    lat, lon = np.meshgrid(
        np.linspace(np.pi / 2, -np.pi / 2, steps[0]),
        np.linspace(-np.pi, np.pi, steps[1]), indexing="ij",
    )
    azimuth = lon + rotation_rad
    x = center_km[0] + radius_km * np.cos(lat) * np.cos(azimuth)
    y = center_km[1] + radius_km * np.cos(lat) * np.sin(azimuth)
    z = center_km[2] + radius_km * np.sin(lat)
    return x, y, z, lat, lon


def _land_fraction() -> np.ndarray | None:
    """Читает маску суши 2°×2° и переносит её в узлы сетки сферы.

    Returns:
        Доля суши в узлах 91×181 или None, если файла маски нет.
    """
    try:
        rows = LAND_MASK.read_text(encoding="ascii").split()
    except OSError:
        return None
    cells = np.array([[char == "#" for char in row] for row in rows], float)
    if cells.shape != (90, 180):
        return None
    # Узел лежит между четырьмя ячейками; по долготе маска замкнута.
    cells = np.pad(cells, ((1, 1), (0, 0)), mode="edge")
    cells = np.concatenate([cells[:, -1:], cells, cells[:, :1]], axis=1)
    return (
        cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]
    ) / 4


def _add_earth(figure: go.Figure, epoch: datetime) -> None:
    """Рисует Землю с материками, повёрнутую на звёздное время эпохи.

    Args:
        figure: Пространственный график в километрах.
        epoch: Эпоха сценария в UTC.
    """
    # Среднее гринвичское звёздное время, IAU 1982 (точность ~0.1 с).
    gmst = np.radians((280.460_618_37 + 360.985_647_366_29 * (
        _julian_date(epoch) - JD_J2000)) % 360)
    radius = EARTH_RADIUS_M / METERS_PER_KM
    x, y, z, lat, _ = _sphere(radius, np.zeros(3), gmst)
    land = _land_fraction()
    if land is None:
        land = np.zeros_like(lat)
    latitude = np.abs(np.degrees(lat))
    desert = np.exp(-((latitude - 25) / 9) ** 2)
    color = np.where(land >= 0.5, 0.52 + 0.24 * desert, 0.42 * land)
    color = np.where(
        (latitude > 80) | ((latitude > 68) & (land >= 0.5)), 1.0, color,
    )
    figure.add_surface(
        x=x, y=y, z=z, surfacecolor=color, cmin=0, cmax=1,
        colorscale=EARTH_COLORS, showscale=False, name="Земля",
        hoverinfo="skip", showlegend=True,
        lighting={"ambient": 0.55, "diffuse": 0.8, "specular": 0.15},
    )
    x, y, z, _, _ = _sphere(radius + 120, np.zeros(3), steps=(31, 61))
    figure.add_surface(
        x=x, y=y, z=z, surfacecolor=np.zeros_like(x),
        colorscale=((0, "#7dd3fc"), (1, "#7dd3fc")), showscale=False,
        opacity=0.12, hoverinfo="skip", name="Атмосфера", showlegend=False,
    )


def _moon_position_km(jd: np.ndarray) -> np.ndarray:
    """Оценивает положение Луны в ECI по главным членам теории движения.

    Точность порядка 0.1° и сотен километров: только для картинки.

    Args:
        jd: Юлианские даты.

    Returns:
        Координаты Луны в км, массив формы (3, N).
    """
    centuries = (np.atleast_1d(jd) - JD_J2000) / 36_525
    mean_lon, anomaly, sun_anomaly, node, elong = np.radians([
        218.316_17 + 481_267.880_88 * centuries,
        134.962_92 + 477_198.867_53 * centuries,
        357.525_43 + 35_999.049_44 * centuries,
        93.272_83 + 483_202.018_73 * centuries,
        297.850_27 + 445_267.111_35 * centuries,
    ])
    arcsec = np.radians(1 / 3600)
    lon = mean_lon + arcsec * (
        22_640 * np.sin(anomaly) + 769 * np.sin(2 * anomaly)
        - 4_586 * np.sin(anomaly - 2 * elong) + 2_370 * np.sin(2 * elong)
        - 668 * np.sin(sun_anomaly) - 412 * np.sin(2 * node)
    )
    lat = arcsec * (
        18_520 * np.sin(node + lon - mean_lon)
        - 526 * np.sin(node - 2 * elong)
    )
    distance = (
        385_000 - 20_905 * np.cos(anomaly)
        - 3_699 * np.cos(2 * elong - anomaly) - 2_956 * np.cos(2 * elong)
    )
    ecliptic = distance * np.array([
        np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat),
    ])
    tilt = np.radians(OBLIQUITY_DEG)
    return np.array([
        ecliptic[0],
        np.cos(tilt) * ecliptic[1] - np.sin(tilt) * ecliptic[2],
        np.sin(tilt) * ecliptic[1] + np.cos(tilt) * ecliptic[2],
    ])


def _add_moon(figure: go.Figure, epoch: datetime) -> None:
    """Рисует Луну на эпоху и её орбиту; по умолчанию они скрыты.

    Args:
        figure: Пространственный график в километрах.
        epoch: Эпоха сценария в UTC.
    """
    jd = _julian_date(epoch)
    center = _moon_position_km(jd)[:, 0]
    x, y, z, lat, lon = _sphere(MOON_RADIUS_KM, center, steps=(31, 61))
    # Пятна «морей» — гладкий узор, а не карта Луны.
    color = 0.6 + 0.2 * np.sin(3 * lon) * np.cos(2 * lat) + 0.1 * np.sin(lat)
    figure.add_surface(
        x=x, y=y, z=z, surfacecolor=color, cmin=0, cmax=1,
        colorscale=MOON_COLORS, showscale=False, name="Луна",
        hoverinfo="name", showlegend=True, visible=False, meta="moon",
    )
    orbit = _moon_position_km(
        jd + np.linspace(-0.5, 0.5, 241) * MOON_PERIOD_DAYS,
    )
    figure.add_scatter3d(
        x=orbit[0], y=orbit[1], z=orbit[2], mode="lines",
        name="Орбита Луны", visible=False, meta="moon", hoverinfo="skip",
        line={"color": "#9ca3af", "dash": "dot"},
    )
    # В истинном масштабе Луна размером в пару пикселей, поэтому есть метка.
    figure.add_scatter3d(
        x=[center[0]], y=[center[1]], z=[center[2]], mode="markers+text",
        name="Луна на эпоху", text=["Луна"], textposition="top center",
        visible=False, meta="moon", showlegend=False,
        marker={"color": "#d1d5db", "size": 6},
        hovertemplate=(
            f"{np.linalg.norm(center):,.0f} км от Земли<extra>Луна</extra>"
        ).replace(",", " "),
    )


def _add_satellite(
    figure: go.Figure, trajectory: models.Trajectory, time_s: float,
) -> None:
    """Рисует условную модель спутника, ориентированную по орбите.

    Модель сильно увеличена, иначе на масштабе Земли её не видно.

    Args:
        figure: Пространственный график в километрах.
        trajectory: Траектория спутника в СИ.
        time_s: Момент в секундах от эпохи.
    """
    state = trajectory.state_at(time_s)
    center = state[:3] / METERS_PER_KM
    radial = center / np.linalg.norm(center)
    along = state[3:] - np.dot(state[3:], radial) * radial
    if np.linalg.norm(along) <= SATELLITE_MIN_SPEED_MPS:
        # Без касательной скорости плоскость орбиты не задана: берём любую
        # ось, перпендикулярную радиусу, чтобы модель не превратилась в NaN.
        axis = np.eye(3)[np.argmin(np.abs(radial))]
        along = np.cross(axis, radial)
    along /= np.linalg.norm(along)
    normal = np.cross(radial, along)
    half = SATELLITE_BODY_KM / 2
    corners = np.array([
        center + half * (a * radial + b * along + c * normal)
        for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)
    ])
    span, width = SATELLITE_PANEL_KM
    panels = np.array([
        center + side * (half + reach) * normal + edge * width / 2 * along
        for side in (-1, 1) for reach in (0, span) for edge in (-1, 1)
    ])
    hover = f"t = {time_s:.0f} с<extra>Спутник</extra>"
    figure.add_mesh3d(
        x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
        i=[0, 0, 4, 4, 0, 0, 2, 2, 0, 0, 1, 1],
        j=[1, 3, 5, 7, 1, 5, 3, 7, 2, 6, 3, 7],
        k=[3, 2, 7, 6, 5, 4, 7, 6, 6, 4, 7, 5],
        color="#d4a72c", flatshading=True, name="Спутник (масштаб увеличен)",
        showlegend=True, legendgroup="satellite", hovertemplate=hover,
    )
    figure.add_mesh3d(
        x=panels[:, 0], y=panels[:, 1], z=panels[:, 2],
        i=[0, 1, 4, 5], j=[1, 3, 5, 7], k=[2, 2, 6, 6],
        color="#1d4ed8", flatshading=True, name="Солнечные панели",
        showlegend=False, legendgroup="satellite", hovertemplate=hover,
    )


def _add_view_buttons(figure: go.Figure) -> None:
    """Добавляет переключатель масштаба: орбита спутника или Земля–Луна.

    Args:
        figure: Пространственный график со всеми рядами.
    """
    near = [trace.meta != "moon" for trace in figure.data]
    figure.update_layout(updatemenus=[{
        "type": "buttons", "direction": "right", "x": 0, "y": 1.08,
        "xanchor": "left", "showactive": True, "bgcolor": "#e5e7eb",
        "font": {"color": "#111827"},
        "buttons": [
            {"label": "Орбита спутника", "method": "restyle",
             "args": [{"visible": near}]},
            {"label": "Земля и Луна", "method": "restyle",
             "args": [{"visible": [True] * len(near)}]},
        ],
    }])


def _show_full_orbits(run: Run) -> None:
    """Показывает орбиты целиком.

    Args:
        run: Результат одного запуска и его траектории.
    """
    result = run.result
    if run.before is None or run.debris is None or result.before is None:
        return
    positions = go.Figure()
    _add_earth(positions, run.scenario.epoch)
    _add_moon(positions, run.scenario.epoch)
    _add_path(positions, run.debris, run.scenario.debris.name, "#f59e0b")
    _add_path(positions, run.before, "Спутник до манёвра", "#38bdf8")
    _add_marker(
        positions, run.before, result.before.closest.t_s, "Сближение до",
        "#ef4444",
    )
    if run.after is not None and result.after is not None and result.best:
        _add_path(positions, run.after, "Спутник после манёвра", "#34d399")
        _add_marker(
            positions, run.after, result.after.closest.t_s, "Сближение после",
            "#a78bfa",
        )
        _add_marker(
            positions, run.after, result.best.t_s, "Импульс", "#facc15",
        )

    _add_satellite(positions, run.after or run.before, 0.0)
    _add_view_buttons(positions)
    positions.update_layout(height=640, scene={
        "xaxis_title": "X, км", "yaxis_title": "Y, км",
        "zaxis_title": "Z, км", "aspectmode": "data",
    })
    st.plotly_chart(positions)


def show_charts(run: Run) -> None:
    """Показывает сближение крупным планом и общий вид орбит.

    Args:
        run: Результат одного запуска и его траектории.
    """
    before = run.result.before
    if run.before is None or run.debris is None or before is None:
        return
    after = run.result.after if run.after is not None else None
    st.subheader("Расстояние в момент сближения")
    st.caption(
        "Точки показывают минимумы за весь расчёт. "
        "Горизонтальная линия — заданный порог."
    )
    st.plotly_chart(_distance_figure(run, before, after))
    with st.expander("Сближения за весь расчёт", expanded=True):
        _show_minima(before, after, run.scenario.horizon_s)
    with st.expander("3D крупным планом"):
        st.caption(
            "Точки показывают положения в один и тот же момент. "
            "Минимум с манёвром может наступить чуть раньше или позже."
        )
        st.plotly_chart(_encounter_scene(run, before.closest))
    with st.expander("Полные орбиты · место импульса"):
        _show_full_orbits(run)


def clear_run() -> None:
    """Сбрасывает результаты при редактировании исходных настроек."""
    st.session_state.pop("run", None)
    st.session_state.pop("budget_trial", None)


def _show_best_attempt(
    result: models.ManeuverResult, threshold_m: float,
) -> None:
    """Показывает лучший проверенный вариант, если он улучшает прогноз.

    Args:
        result: Результат расчёта в исходных ограничениях.
        threshold_m: Требуемая минимальная дистанция в метрах с запасом.
    """
    if result.before is None:
        return
    best = max(
        (item for item in result.candidates if item.after is not None),
        key=lambda item: (item.after.closest.distance_m, -item.impulse.dv_mps),
        default=None,
    )
    if best is None:
        st.caption("В текущих ограничениях нет рассчитанного импульса.")
    elif best.after.closest.distance_m <= result.before.closest.distance_m:
        st.caption("Ни один проверенный импульс не улучшил исходную дистанцию.")
    else:
        distance = best.after.closest.distance_m
        st.info(
            f"Лучший проверенный вариант в текущих ограничениях: "
            f"{distance:.2f} м. До цели с запасом не хватает "
            f"{threshold_m - distance:.2f} м. "
            f"Δv = {best.impulse.dv_mps:.4f} м/с, "
            f"момент импульса {best.impulse.t_s:.2f} с от начала."
        )


def _show_alternatives(run: Run) -> None:
    """Показывает варианты при недостаточной дистанции.

    Args:
        run: Исходный расчёт с результатом без допустимого манёвра.
    """
    limits = run.scenario.limits
    threshold = run.scenario.safe_distance_m
    required = threshold + run.scenario.numerics.distance_margin_m
    _show_best_attempt(run.result, required)

    with st.expander("Проверить больший лимит Δv"):
        st.caption(
            "Пробный расчёт с другим бюджетом. Исходные ограничения "
            "и результат сохраняются."
        )
        with st.form("budget_trial_form"):
            budget = st.number_input(
                "Пробный лимит Δv, м/с", min_value=float(limits.dv_max_mps),
                value=float(limits.dv_max_mps), step=0.05, format="%.3f",
            )
            submitted = st.form_submit_button("Проверить лимит")
        if submitted:
            st.session_state.pop("budget_trial", None)
            if budget <= limits.dv_max_mps:
                st.error("Укажите пробный лимит выше исходного.")
            else:
                try:
                    trial_scenario = replace(
                        run.scenario, limits=replace(limits, dv_max_mps=budget),
                    )
                    with st.spinner("Проверяем пробный лимит Δv…"):
                        trial = calculate(trial_scenario)
                    st.session_state["budget_trial"] = (
                        budget, trial.result,
                    )
                except (ValueError, models.PropagationError) as exc:
                    st.error(f"Пробный расчёт не выполнен: {exc}")

        saved = st.session_state.get("budget_trial")
        if saved is None:
            return
        trial_budget, result = saved
        st.caption(f"Проверенный пробный лимит: {trial_budget:g} м/с.")
        if result.best is not None and result.after is not None:
            impulse = result.best
            st.info(
                f"При пробном лимите найден вариант: Δv "
                f"{impulse.dv_mps:.4f} м/с в момент {impulse.t_s:.2f} с. "
                f"Минимум {result.after.closest.distance_m:.2f} м."
            )
        elif result.status is models.Status.NO_FEASIBLE_CANDIDATE:
            st.warning(
                "При пробном лимите подходящий манёвр тоже не найден."
            )
            _show_best_attempt(result, required)
        elif result.status is models.Status.PROPAGATION_FAILED:
            st.error(result.message or "Не удалось рассчитать траектории.")


def show_result(run: Run) -> None:
    """Показывает исход расчёта и действие скачивания отчёта.

    Args:
        run: Результат одного запуска с его исходными параметрами.
    """
    result = run.result
    status = models.Status
    if result.status is status.ALREADY_SAFE:
        st.success(
            "На заданном горизонте исходная дистанция достигает порога "
            "с учётом запаса."
        )
    elif result.status is status.FEASIBLE:
        st.success("Найден допустимый импульс среди проверенных кандидатов.")
    elif result.status is status.NO_FEASIBLE_CANDIDATE:
        st.warning("Среди проверенных кандидатов допустимый манёвр не найден.")
    else:
        st.error(result.message or "Не удалось рассчитать траектории.")

    metrics = summarize(
        result, scenario=run.scenario, compute_time_s=run.elapsed_s,
    )
    st.caption(
        f"Эпоха UTC: {run.scenario.epoch.isoformat()} · "
        f"{run.scenario.frame} · Горизонт: {run.scenario.horizon_s:g} с · "
        f"Расчёт: {run.elapsed_s:.2f} с"
    )
    columns = st.columns(3)
    for column, side, label in zip(
        columns, ("before", "after"), ("Минимум до", "Минимум после"),
    ):
        approach = metrics[side]
        if approach is not None:
            column.metric(label, f"{approach['d_min_m']:.2f} м")
            column.caption(f"Время от эпохи: {approach['t_min_s']:.3f} с")
    delta_v = metrics["dv_mps"]
    if delta_v is not None:
        columns[2].metric("Δv", f"{delta_v:.4f} м/с")
        if metrics["impulse_t_s"] is not None:
            columns[2].caption(
                f"Время импульса: {metrics['impulse_t_s']:.3f} с",
            )

    if result.status is status.NO_FEASIBLE_CANDIDATE:
        _show_alternatives(run)
    show_charts(run)
    st.download_button(
        "Скачать JSON-отчёт",
        export_result_json(
            run.scenario, result, candidates=run.candidates,
            compute_time_s=run.elapsed_s,
        ),
        file_name=f"{run.scenario.name}-result.json",
        mime="application/json",
    )


def settings(scenario: models.Scenario) -> tuple[dict, bool]:
    """Собирает настройки с отдельным состоянием для каждого сценария.

    Args:
        scenario: Сценарий со значениями по умолчанию.

    Returns:
        Настройки и признак нажатия кнопки запуска.
    """
    prefix = scenario.name
    limits = scenario.limits

    def number(label: str, value: float, step: float, key: str) -> float:
        """Создаёт числовое поле со сбросом предыдущего результата.

        Args:
            label: Подпись поля с единицами.
            value: Исходное значение.
            step: Шаг редактирования.
            key: Ключ поля в пределах сценария.

        Returns:
            Текущее числовое значение.
        """
        return st.number_input(
            label, value=float(value), step=step, key=f"{prefix}-{key}",
            on_change=clear_run, format="%.3f",
        )

    threshold = number(
        "Безопасная дистанция, м", scenario.safe_distance_m, 100.0, "distance",
    )
    horizon = number("Горизонт, с", scenario.horizon_s, 60.0, "horizon")
    budget = number("Максимальный Δv, м/с", limits.dv_max_mps, 0.05, "budget")
    with st.expander("Окно манёвра"):
        earliest = number("Начало, с", limits.t_earliest_s, 60.0, "start")
        latest = number("Конец, с", limits.t_latest_s, 60.0, "end")
    with st.expander("Дополнительные силы"):
        forces = {
            key: st.checkbox(
                label, value=getattr(scenario.forces, key),
                key=f"{prefix}-{key}", on_change=clear_run,
            )
            for key, label in (
                ("j2", "Несферичность Земли (J2)"),
                ("drag", "Атмосферное сопротивление"),
                ("moon", "Притяжение Луны"), ("sun", "Притяжение Солнца"),
            )
        }
        st.caption(
            "Центральная гравитация учитывается всегда. Атмосфера — "
            "статическая модель Vallado, Луна и Солнце — формулы низкой "
            "точности. Сценарии построены без возмущений, поэтому с ними "
            "сближение может сместиться или исчезнуть."
        )
    return {
        "safe_distance_m": threshold, "horizon_s": horizon,
        "limits": (budget, earliest, latest), "forces": forces,
    }, st.button("Рассчитать", type="primary")


def _fmt_m(approach: models.Approach | None, radius_m: float) -> str:
    """Точная дистанция в метрах или граница скрининга.

    Args:
        approach: Сближение или None, если объект дальше радиуса.
        radius_m: Радиус скрининга, м.

    Returns:
        Текст для таблицы.
    """
    if approach is None:
        return f"> {radius_m / METERS_PER_KM:g} км"
    return f"{approach.distance_m:,.0f}"


def _fmt_impulse(impulse: models.Impulse | None,
                 checks: tuple[fleet.CandidateCheck, ...] = ()) -> str:
    """Короткое описание импульса с направлением вдоль орбиты.

    Args:
        impulse: Импульс или None.
        checks: Журнал кандидатов с компонентами RTN.

    Returns:
        Текст «Δv ±T при t».
    """
    if impulse is None:
        return "—"
    along = next((c.rtn_mps[1] for c in checks if c.impulse is impulse), None)
    sign = "" if along is None else (" +T" if along > 0 else " −T")
    return f"{impulse.dv_mps:.3f} м/с{sign} при t = {impulse.t_s:g} с"


def show_catalog() -> None:
    """Прототип: скрининг каталога и выбор манёвра с учётом соседей."""
    st.info(
        "Прототип расширения. Синтетический каталог: tools/build_catalog.py "
        "--count N. Скрининг аналитический (Кеплер), точный расчёт RK45 "
        "только для подозрительных пар. Дистанции детерминированные, "
        "это не вероятность столкновения."
    )
    try:
        cat = fleet.load_catalog(CATALOG_PATH)
    except (ValueError, OSError, KeyError) as exc:
        st.error(f"Не удалось загрузить каталог: {exc}")
        return
    st.caption(
        f"{cat.name}: {len(cat.ids):,} объектов · порог "
        f"{cat.base.safe_distance_m:g} м · горизонт {cat.base.horizon_s:g} с"
    )
    if st.button("Проверить каталог и подобрать манёвр", type="primary"):
        with st.spinner("Фильтр по высотам, скрининг и перебор манёвров…"):
            st.session_state["fleet"] = fleet.select_maneuver(cat)
    result = st.session_state.get("fleet")
    if result is None:
        return

    checks = result.checks
    status = models.Status
    if result.status is status.FEASIBLE:
        st.success(f"Выбран манёвр: {_fmt_impulse(result.best, checks)}.")
    elif result.status is status.ALREADY_SAFE:
        st.success("Опасных сближений с каталогом нет.")
    elif result.status is status.NO_FEASIBLE_CANDIDATE:
        st.warning("Все кандидаты создают сближение ближе порога.")
    else:
        st.error(result.message)
    if result.naive is not None and result.naive is not result.best:
        st.caption(
            "Без учёта соседей был бы выбран "
            f"{_fmt_impulse(result.naive, checks)}; он создаёт новое "
            "сближение."
        )
    stats = result.stats
    if stats is not None:
        columns = st.columns(4)
        columns[0].metric("В каталоге", f"{stats.total:,}")
        columns[1].metric("После фильтра высот", f"{stats.after_altitude:,}")
        columns[2].metric("Ближе радиуса скрининга", f"{stats.flagged:,}")
        columns[3].metric("Угрозы", len(result.threats))
        radius = stats.screen_radius_m
    else:
        radius = 0.0

    st.subheader("Сосед → минимум до/после, м")
    st.dataframe([{
        "Объект": row.name,
        "Тип": KIND_LABELS.get(row.kind, row.kind),
        "Высоты, км": f"{row.band_km[0]:,.0f}–{row.band_km[1]:,.0f}",
        "Минимум до": _fmt_m(row.before, radius),
        "Минимум после": _fmt_m(row.after, radius),
    } for row in result.rows], hide_index=True, use_container_width=True)

    rejected = [check for check in checks if not check.admissible]
    with st.expander(f"Отклонённые кандидаты: {len(rejected)}"):
        st.dataframe([{
            "Импульс": _fmt_impulse(check.impulse, checks),
            "Ближайший": check.worst_name or "—",
            "Минимум, м": _fmt_m(check.worst, radius),
            "Причина": check.reason,
        } for check in rejected], hide_index=True, use_container_width=True)
    st.download_button(
        "Скачать JSON-отчёт каталога",
        json.dumps(fleet.report(cat, result), ensure_ascii=False, indent=2),
        file_name=f"{cat.name}-result.json", mime="application/json",
    )


def main() -> None:
    """Запускает интерфейс Streamlit."""
    st.set_page_config(page_title="OrbitGuard", layout="wide")
    st.title("OrbitGuard")
    mode = st.sidebar.radio(
        "Режим", ("Пара объектов", "Каталог (прототип)"), horizontal=True,
    )
    if mode != "Пара объектов":
        show_catalog()
        return
    paths = scenario_paths(SCENARIO_DIR)
    if not paths:
        st.error("В папке scenarios нет доступных сценариев.")
        return

    with st.sidebar:
        selected = st.selectbox(
            "Сценарий", paths, on_change=clear_run,
            format_func=lambda path: SCENARIO_LABELS.get(path.stem, path.stem),
        )
        try:
            scenario = load_scenario(selected)
        except (ValueError, OSError) as exc:
            st.error(f"Не удалось загрузить сценарий: {exc}")
            return
        values, submitted = settings(scenario)

    if scenario.synthetic:
        st.info(
            "Синтетические начальные данные. Графики строятся расчётом RK45."
        )
    if submitted:
        clear_run()
        try:
            scenario = replace(
                scenario, safe_distance_m=values["safe_distance_m"],
                horizon_s=values["horizon_s"],
                limits=models.ManeuverLimits(*values["limits"]),
                forces=replace(scenario.forces, **values["forces"]),
            )
            with st.spinner("Рассчитываем траектории и проверяем манёвры…"):
                st.session_state["run"] = calculate(scenario)
        except models.UnsupportedForceError as exc:
            st.error(f"Выбранная сила пока не поддерживается: {exc}")
        except ValueError as exc:
            st.error(f"Проверьте настройки сценария: {exc}")
        except models.PropagationError as exc:
            st.error(f"Сбой распространения: {exc}")

    if "run" in st.session_state:
        show_result(st.session_state["run"])
    elif not submitted:
        st.caption("Выберите сценарий и нажмите «Рассчитать».")


if __name__ == "__main__":
    main()
