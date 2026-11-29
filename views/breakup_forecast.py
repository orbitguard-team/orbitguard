"""Прогноз облака обломков по модели NASA SBM рядом с реальным DBSCAN."""

import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from sgp4 import omm
from sgp4.api import Satrec, jday
import streamlit as st

from orbitguard import breakup
from orbitguard.catalog import kepler_states
from orbitguard.constants import MU_EARTH_M3_S2
from orbitguard.debris_clusters import cluster_positions

CATALOG = Path(__file__).resolve().parents[1] / "catalogs" / "iridium33"
START = datetime(2026, 11, 29, 0, tzinfo=timezone.utc)
PARENT = "IRIDIUM 33"
HORIZON_H = 24
STEP_S = 120.0
EPS_KM, MIN_SAMPLES = 600, 3
METERS_PER_KM = 1000
SECONDS_PER_HOUR = 3600
# Iridium 33 и Космос 2251, 10.02.2009: массы и скорость удара, СИ.
IRIDIUM_KG, COSMOS_KG, IMPACT_MPS = 560.0, 900.0, 11_700.0


@st.cache_data
def _real_states() -> tuple[np.ndarray, np.ndarray]:
    """Состояния остатка Iridium 33 и его обломков на START через SGP4.

    Returns:
        Состояние остатка (6,) и обломков (M, 6) в TEME, м и м/с.
    """
    jd, fraction = jday(START.year, START.month, START.day, 0, 0, 0)
    parent, debris = None, []
    with (CATALOG / "elements.csv").open(encoding="utf-8", newline="") as data:
        for row in csv.DictReader(data):
            satellite = Satrec()
            omm.initialize(satellite, row)
            error, position, velocity = satellite.sgp4(jd, fraction)
            if error:
                continue
            state = np.concatenate((position, velocity)) * METERS_PER_KM
            if row["OBJECT_NAME"] == PARENT:
                parent = state
            elif row["OBJECT_NAME"].startswith(f"{PARENT} DEB"):
                debris.append(state)
    return parent, np.asarray(debris)


@st.cache_data
def _cloud(event: breakup.Event, share: float, seed: int) -> dict:
    """Синтетическое облако на орбите остатка Iridium 33.

    Args:
        event: Параметры разрушения.
        share: Доля фрагментов, принадлежащих Iridium 33.
        seed: Зерно генератора.

    Returns:
        Число фрагментов до и после отбора, их массу и состояния.
    """
    rng = np.random.default_rng(seed)
    fragments = breakup.sample_fragments(event, rng)
    total = len(fragments.lc_m)
    fragments = fragments.select(rng.random(total) < share)
    states = breakup.cloud_states(_real_states()[0], fragments)
    alive = breakup.on_orbit(states)
    return {"total": total, "own": len(alive), "states": states[alive],
            "mass_kg": float(fragments.mass_kg.sum())}


@st.cache_data
def _encounters(cloud: np.ndarray, radius_km: float) -> tuple[np.ndarray, ...]:
    """Первые опасные сближения за сутки: реальные пары и пары с облаком.

    Args:
        cloud: (N, 6) синтетические фрагменты, м и м/с.
        radius_km: Радиус опасного сближения, км.

    Returns:
        Моменты для пар реальный–реальный и синтетика–реальный, с.
    """
    times = np.arange(0, HORIZON_H * SECONDS_PER_HOUR + STEP_S, STEP_S)
    real = _real_states()[1]
    radius = radius_km * METERS_PER_KM
    return (breakup.first_encounters(real, None, times, radius),
            breakup.first_encounters(cloud, real, times, radius))


def _positions_km(states: np.ndarray, hours: float) -> np.ndarray:
    """Положения по Кеплеру через заданное число часов.

    Args:
        states: (N, 6) состояния на START, м и м/с.
        hours: Время после START, ч.

    Returns:
        (N, 3) положения, км.
    """
    moment = np.array([hours * SECONDS_PER_HOUR])
    return kepler_states(states, moment)[:, 0, :3] / METERS_PER_KM


def _elements(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Наклонение и число оборотов в сутки по задаче двух тел.

    Args:
        states: (N, 6) состояния, м и м/с.

    Returns:
        Наклонение, градусы, и среднее движение, об/сутки.
    """
    position, velocity = states[:, :3], states[:, 3:]
    moment = np.cross(position, velocity)
    tilt = np.degrees(np.arccos(moment[:, 2] / np.linalg.norm(moment, axis=1)))
    sma = 1 / (2 / np.linalg.norm(position, axis=1)
               - np.einsum("ij,ij->i", velocity, velocity) / MU_EARTH_M3_S2)
    return tilt, np.sqrt(MU_EARTH_M3_S2 / sma**3) * 86_400 / (2 * np.pi)


def _scene(cloud_km: np.ndarray, real_km: np.ndarray) -> go.Figure:
    """3D-сцена: синтетика по группам DBSCAN и реальные обломки.

    Args:
        cloud_km: (N, 3) синтетические фрагменты, км.
        real_km: (M, 3) реальные обломки, км.

    Returns:
        График Plotly.
    """
    figure = go.Figure()
    figure.add_scatter3d(
        x=real_km[:, 0], y=real_km[:, 1], z=real_km[:, 2], mode="markers",
        name=f"Реальные (CelesTrak) · {len(real_km)}",
        marker={"color": "#778291", "size": 3},
    )
    labels = cluster_positions(cloud_km, EPS_KM, MIN_SAMPLES)
    palette = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
    for label in sorted(set(labels)):
        members = cloud_km[labels == label]
        name = "вне групп" if label < 0 else f"группа {label + 1}"
        figure.add_scatter3d(
            x=members[:, 0], y=members[:, 1], z=members[:, 2],
            mode="markers", name=f"Синтетика NASA SBM, {name} · {len(members)}",
            marker={"symbol": "diamond", "size": 3, "color": (
                "#b0b7c3" if label < 0 else palette[label % len(palette)])},
        )
    figure.update_layout(
        height=560, margin={"l": 0, "r": 0, "t": 8, "b": 0},
        uirevision="breakup", scene={
            "xaxis_title": "X, км", "yaxis_title": "Y, км",
            "zaxis_title": "Z, км", "aspectmode": "data"},
    )
    return figure


def _groups_over_time(cloud: np.ndarray, real: np.ndarray) -> go.Figure:
    """Число групп DBSCAN по часам для синтетики и реального снимка.

    Args:
        cloud: (N, 6) синтетика, м и м/с.
        real: (M, 6) реальные обломки, м и м/с.

    Returns:
        Линейный график.
    """
    hours = np.arange(HORIZON_H + 1)
    figure = go.Figure()
    for states, name in ((cloud, "Синтетика NASA SBM"),
                         (real, "Реальные (CelesTrak)")):
        counts = [len(set(cluster_positions(
            _positions_km(states, hour), EPS_KM, MIN_SAMPLES)) - {-1})
            for hour in hours]
        figure.add_scatter(x=hours, y=counts, mode="lines+markers", name=name)
    figure.update_layout(height=320, xaxis_title="Часы после разрушения",
                         yaxis_title="Групп DBSCAN",
                         margin={"l": 5, "r": 5, "t": 10, "b": 5})
    return figure


def _growth(real: np.ndarray, extra: np.ndarray, radius_km: float
            ) -> go.Figure:
    """Накопленное число пар с опасным сближением.

    Args:
        real: Моменты первых сближений реальных пар, с.
        extra: Моменты сближений синтетика–реальные, с.
        radius_km: Радиус сближения, км.

    Returns:
        Ступенчатый график.
    """
    figure = go.Figure()
    both = np.sort(np.concatenate((real, extra)))
    for moments, name in ((real, "Без разрушения (реальные)"),
                          (both, "После разрушения (+ синтетика)")):
        hours = np.concatenate(([0], moments / SECONDS_PER_HOUR, [HORIZON_H]))
        count = np.concatenate(([0], np.arange(1, moments.size + 1),
                                [moments.size]))
        figure.add_scatter(x=hours, y=count, mode="lines", name=name,
                           line={"shape": "hv"})
    figure.update_layout(
        height=320, xaxis_title="Часы после разрушения",
        yaxis_title=f"Пар ближе {radius_km:g} км",
        margin={"l": 5, "r": 5, "t": 10, "b": 5})
    return figure


def _event_inputs() -> tuple[breakup.Event, float, int]:
    """Поля ввода параметров разрушения.

    Returns:
        Событие, доля фрагментов Iridium 33 и зерно генератора.
    """
    kind = st.radio("Тип разрушения", ("Столкновение", "Взрыв"),
                    horizontal=True)
    left, middle, right = st.columns(3)
    target = left.number_input("Масса Iridium 33, кг", 1.0, 10_000.0,
                               IRIDIUM_KG)
    lc_min = right.select_slider("Наименьший фрагмент, м",
                                 (0.05, 0.1, 0.2, 0.5), 0.1)
    seed = int(right.number_input("Зерно генератора", 0, 10**6, 2009))
    if kind == "Взрыв":
        scale = middle.number_input("Коэффициент S", 0.1, 5.0, 1.0)
        event = breakup.Event("explosion", target, lc_min_m=lc_min,
                              scale=scale)
        return event, 1.0, seed
    projectile = middle.number_input("Масса Космос 2251, кг", 1.0,
                                     10_000.0, COSMOS_KG)
    speed = left.number_input("Скорость удара, км/с", 0.1, 20.0,
                              IMPACT_MPS / METERS_PER_KM)
    event = breakup.Event("collision", target, projectile,
                          speed * METERS_PER_KM, lc_min_m=lc_min)
    return event, target / (target + projectile), seed


def show_forecast() -> None:
    """Страница прогноза облака и сравнения с реальными группами."""
    st.set_page_config(page_title="OrbitGuard · Прогноз разрушения",
                       layout="wide")
    st.title("Прогноз облака после разрушения (NASA SBM)")
    st.caption(
        "DBSCAN на странице «Скопления обломков» показывает, где облака "
        "сейчас (наблюдение). Здесь стандартная модель разрушения NASA "
        "(Johnson et al., 2001) прогнозирует новое облако. Повторяем "
        "столкновение Iridium 33 и Космос 2251 на текущей орбите остатка "
        "Iridium 33 в 00:00 UTC 29.11.2026. Ромбы — **синтетические "
        "данные модели**, серые точки — **реальные данные CelesTrak**. "
        "Движение по Кеплеру без возмущений, система TEME."
    )
    event, share, seed = _event_inputs()
    cloud = _cloud(event, share, seed)
    states = cloud["states"]
    _, real = _real_states()
    columns = st.columns(4)
    columns[0].metric(f"Фрагментов ≥ {event.lc_min_m:g} м", cloud["total"])
    columns[1].metric("Из них Iridium 33", cloud["own"])
    columns[2].metric("Остались на орбите", len(states))
    columns[3].metric("Масса фрагментов Iridium, кг", f"{cloud['mass_kg']:.0f}")
    if event.kind == "collision":
        st.write("Столкновение **катастрофическое** (≥ 40 Дж/г)."
                 if breakup.is_catastrophic(event)
                 else "Столкновение **некатастрофическое** (< 40 Дж/г).")
    if not states.size:
        st.info("При этих параметрах на орбите не осталось фрагментов.")
        return

    hours = st.slider("Часы после разрушения", 0.0, float(HORIZON_H), 1.0,
                      0.5)
    st.plotly_chart(_scene(_positions_km(states, hours),
                           _positions_km(real, hours)))
    st.subheader("Как облако расходится: группы DBSCAN")
    st.plotly_chart(_groups_over_time(states, real))

    st.subheader("Опасные сближения за сутки")
    radius = st.select_slider("Радиус сближения, км", (1, 5, 10, 25), 10)
    before, extra = _encounters(states, radius)
    st.plotly_chart(_growth(before, extra, radius))
    st.caption(
        f"Реальных пар: {before.size}; добавилось пар синтетика–реальные: "
        f"{extra.size}. Векторный Кеплер и линейный минимум на шаге "
        f"{STEP_S:g} с, как в скрининге каталога."
    )

    st.subheader("Сверка с реальным облаком Iridium 33")
    tilt, motion = _elements(states)
    real_tilt, real_motion = _elements(real)
    st.table([
        {"Величина": name, "Синтетика NASA SBM": f"{mine:.3f}",
         "Реальные (CelesTrak)": f"{theirs:.3f}"}
        for name, mine, theirs in (
            ("Среднее наклонение, °", tilt.mean(), real_tilt.mean()),
            ("Разброс наклонения σ, °", tilt.std(), real_tilt.std()),
            ("Разброс об/сутки σ", motion.std(), real_motion.std()),
        )
    ])
    st.caption(
        "Реальный снимок сделан через 17 лет после события: атмосфера уже "
        "убрала фрагменты с большим A/m и большим Δv, поэтому реальный "
        "разброс уже, а групп DBSCAN меньше. Плоскость орбиты должна "
        "совпадать, разброс синтетики — охватывать реальный."
    )


show_forecast()
