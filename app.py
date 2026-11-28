"""Интерфейс расчёта сближений и импульсных манёвров OrbitGuard."""

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from orbitguard import models
from orbitguard.constants import EARTH_RADIUS_M
from orbitguard.maneuver import build_rtn_candidates, search_maneuver
from orbitguard.metrics import export_result_json, summarize
from orbitguard.propagation import propagate
from orbitguard.scenarios import load_scenario, scenario_paths


SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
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


def _add_distance(
    figure: go.Figure, satellite: models.Trajectory, debris: models.Trajectory,
    approach: models.Approach, name: str, color: str,
) -> None:
    """Сравнивает положения объектов в одни и те же моменты времени.

    Args:
        figure: График расстояния.
        satellite: Траектория спутника в СИ.
        debris: Траектория второго объекта в СИ.
        approach: Рассчитанный минимум расстояния.
        name: Название ряда.
        color: Цвет линии и маркера.
    """
    times = np.union1d(satellite.t_s, debris.t_s)
    times = np.union1d(times, [approach.t_s])
    distances = [
        np.linalg.norm(
            satellite.state_at(float(time))[:3]
            - debris.state_at(float(time))[:3]
        ) / METERS_PER_KM
        for time in times
    ]
    figure.add_scatter(
        x=times, y=distances, mode="lines", name=name, line={"color": color},
    )
    figure.add_scatter(
        x=[approach.t_s], y=[approach.distance_m / METERS_PER_KM],
        mode="markers", name=f"Минимум · {name.lower()}",
        marker={"color": color, "size": 9},
    )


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


def show_charts(run: Run) -> None:
    """Строит графики рассчитанных траекторий и расстояния.

    Args:
        run: Результат одного запуска и его траектории.
    """
    result = run.result
    if run.before is None or run.debris is None or result.before is None:
        return
    positions = go.Figure()
    distances = go.Figure()
    _add_earth(positions, run.scenario.epoch)
    _add_moon(positions, run.scenario.epoch)
    _add_path(positions, run.debris, run.scenario.debris.name, "#f59e0b")
    _add_path(positions, run.before, "Спутник до манёвра", "#38bdf8")
    _add_marker(
        positions, run.before, result.before.closest.t_s, "Сближение до",
        "#ef4444",
    )
    _add_distance(
        distances, run.before, run.debris, result.before.closest,
        "До манёвра", "#38bdf8",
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
        _add_distance(
            distances, run.after, run.debris, result.after.closest,
            "После манёвра", "#34d399",
        )
        distances.add_vline(
            x=result.best.t_s, line_dash="dot", annotation_text="Импульс",
        )

    _add_satellite(positions, run.after or run.before, 0.0)
    _add_view_buttons(positions)
    positions.update_layout(height=640, scene={
        "xaxis_title": "X, км", "yaxis_title": "Y, км",
        "zaxis_title": "Z, км", "aspectmode": "data",
    })
    distances.add_hline(
        y=run.scenario.safe_distance_m / METERS_PER_KM,
        line_dash="dash", annotation_text="Порог",
    )
    distances.update_layout(
        xaxis_title="Время от эпохи, с", yaxis_title="Расстояние, км",
    )
    st.subheader("Траектории")
    st.plotly_chart(positions)
    st.subheader("Расстояние между объектами")
    st.plotly_chart(distances)


def clear_run() -> None:
    """Сбрасывает результат, когда пользователь редактирует вход."""
    st.session_state.pop("run", None)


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


def main() -> None:
    """Запускает интерфейс Streamlit."""
    st.set_page_config(page_title="OrbitGuard", layout="wide")
    st.title("OrbitGuard")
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
