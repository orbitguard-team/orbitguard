"""Демонстрация пространственных групп отслеживаемых обломков."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from sgp4 import omm
from sgp4.api import Satrec, jday
import streamlit as st

from orbitguard.debris_clusters import bounding_sphere, cluster_positions

CATALOG = Path(__file__).resolve().parents[1] / "catalogs" / "iridium33"
SOURCE = (
    "https://celestrak.org/NORAD/elements/"
    "gp.php?GROUP=iridium-33-debris&FORMAT=csv"
)
START = datetime(2026, 11, 29, 0, tzinfo=timezone.utc)


@st.cache_data
def _positions(minutes: int) -> tuple[np.ndarray, list[str], int]:
    """Распространяет элементы каталога на общий момент в TEME.

    Args:
        minutes: Минуты от начала демонстрационного окна.

    Returns:
        Положения в километрах, подписи точек и число ошибок SGP4.
    """
    epoch = START + timedelta(minutes=minutes)
    jd, fraction = jday(
        epoch.year, epoch.month, epoch.day, epoch.hour, epoch.minute, 0,
    )
    positions, names = [], []
    failed = 0
    with (CATALOG / "elements.csv").open(encoding="utf-8", newline="") as data:
        for row in csv.DictReader(data):
            if not row["OBJECT_NAME"].startswith("IRIDIUM 33 DEB"):
                continue
            satellite = Satrec()
            omm.initialize(satellite, row)
            error, position, _ = satellite.sgp4(jd, fraction)
            if error or not np.all(np.isfinite(position)):
                failed += 1
                continue
            positions.append(position)
            names.append(f'{row["OBJECT_NAME"]} · NORAD {row["NORAD_CAT_ID"]}')
    return np.asarray(positions, dtype=float).reshape(-1, 3), names, failed


def _sphere(center: np.ndarray, radius: float, color: str) -> go.Surface:
    """Готовит полупрозрачную оболочку для графика.

    Args:
        center: Центр в километрах.
        radius: Радиус в километрах.
        color: Цвет оболочки.

    Returns:
        Поверхность сферы Plotly.
    """
    longitude, latitude = np.meshgrid(
        np.linspace(0, 2 * np.pi, 37), np.linspace(-np.pi/2, np.pi/2, 19),
    )
    return go.Surface(
        x=center[0] + radius * np.cos(latitude) * np.cos(longitude),
        y=center[1] + radius * np.cos(latitude) * np.sin(longitude),
        z=center[2] + radius * np.sin(latitude),
        colorscale=[[0, color], [1, color]], showscale=False,
        opacity=0.16, hoverinfo="skip", showlegend=False,
    )


def _figure(
    points: np.ndarray, names: list[str], labels: np.ndarray,
    padding_km: float, show_envelopes: bool,
) -> go.Figure:
    """Рисует группы и одиночные объекты в одинаковом масштабе по осям.

    Args:
        points: Положения фрагментов TEME, км.
        names: Подписи фрагментов.
        labels: Номера групп и −1 для отдельных точек.
        padding_km: Запас вокруг крайних точек, км.
        show_envelopes: Нужно ли рисовать оболочки.

    Returns:
        Интерактивный график Plotly.
    """
    figure = go.Figure()
    palette = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
    for label in sorted(set(labels), key=lambda value: (value < 0, value)):
        indices = np.flatnonzero(labels == label)
        members = points[indices]
        color = "#778291" if label < 0 else palette[label % len(palette)]
        group_name = "Вне групп" if label < 0 else f"Группа {label + 1}"
        if label >= 0 and show_envelopes:
            center, radius = bounding_sphere(members, padding_km)
            figure.add_trace(_sphere(center, radius, color))
        figure.add_trace(go.Scatter3d(
            x=members[:, 0], y=members[:, 1], z=members[:, 2],
            mode="markers", marker={"color": color, "size": 5},
            name=f"{group_name} · {len(indices)}",
            text=[names[i] for i in indices],
            hovertemplate="%{text}<extra>%{fullData.name}</extra>",
        ))
    figure.update_layout(
        height=620, margin={"l": 0, "r": 0, "t": 8, "b": 0},
        scene={"xaxis_title": "X, км", "yaxis_title": "Y, км",
               "zaxis_title": "Z, км", "aspectmode": "data"},
        uirevision="debris-clusters",
    )
    return figure


def show_clusters() -> None:
    """Показывает группы фрагментов Iridium 33 в выбранный момент."""
    st.set_page_config(page_title="OrbitGuard · Скопления обломков",
                       layout="wide")
    st.title("Скопления обломков Iridium 33")
    st.caption(
        "Используется сохранённый в репозитории снимок от 29 ноября 2026. "
        f"[Текущие данные CelesTrak GP]({SOURCE}). "
        "Положения рассчитаны через SGP4 в системе TEME."
    )
    minutes = st.slider("Минуты от 00:00 UTC 29 ноября 2026", 0, 240, 0, 5)
    with st.expander("Настройки группировки"):
        eps = st.slider("Радиус соседства, км", 10, 2000, 600, 10)
        minimum = st.slider("Минимум точек в окрестности", 2, 10, 3)
        padding = st.slider("Запас оболочки, км", 0, 200, 20, 5)
        envelopes = st.checkbox("Показать оболочки", value=True)

    points, names, failed = _positions(minutes)
    labels = cluster_positions(points, eps, minimum)
    groups = len(set(labels) - {-1})
    outside = int(np.count_nonzero(labels < 0))
    epoch = START + timedelta(minutes=minutes)
    st.write(
        f"**{epoch:%H:%M} UTC** · Групп: **{groups}** · "
        f"Вне групп: **{outside}** из **{len(points)}** фрагментов"
    )
    if failed:
        st.warning(f"SGP4 не вернул координаты для {failed} фрагментов.")
    if not groups:
        st.info("При этих настройках группы не найдены.")
    st.plotly_chart(_figure(points, names, labels, padding, envelopes))
    st.caption(
        "Оболочки показывают геометрию групп в выбранный момент. "
        "Подбор манёвра и проверка по отдельным объектам идут на странице "
        "«Доп. функции». Мелкие фрагменты без орбит в каталоге не показаны."
    )


show_clusters()
