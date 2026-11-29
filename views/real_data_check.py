"""Страница «Проверка на реальных данных»: прогноз против эфемериды NASA.

Файлы CCSDS OEM лежат в data/ (описание — docs/archive.md). Начальное
состояние — точка архива, дальше RK45 OrbitGuard; ошибка — расстояние до
архивной точки в каждом узле файла.
"""

import datetime
import importlib
import math
import pathlib
import sys
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from orbitguard import archive, models, real_scenario
from orbitguard import probability as risk

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Расчёт и графики основного экрана (app.py в корне репозитория).
app = importlib.import_module("app")

DATA_DIR = ROOT / "data"
# Испытаний Монте-Карло: условная оценка Pc точна уже на десятках тысяч.
PC_SAMPLES = 20_000
SCENARIO_INTRO = """
**Сценарий уклонения на реальной орбите.** Спутник — МКС: положение,
скорость, масса, площадь и Cd взяты из выбранного файла NASA. Обломок —
**синтетический**: он подлетает к МКС через заданное время на заданную
дистанцию сбоку под углом 30°. Дальше обычный расчёт OrbitGuard со всеми
силами (J2, атмосфера, Луна, Солнце): поиск сближения, вероятность
столкновения Pc (Монте-Карло), самый дешёвый манёвр, 3D до и после.
"""
OEM_SUFFIXES = (".txt", ".oem")
SECONDS_PER_HOUR = archive.SECONDS_PER_HOUR
METERS_PER_KM = archive.METERS_PER_KM
MAIN_CASES = ("центральное поле", "+J2")
CASE_NAMES = {"центральное поле": "без J2", "+J2": "с J2"}
INTRO = """
**Что проверяем.** Берём реальную точную эфемериду МКС из открытого
архива NASA. Первая точка файла — начальное положение и скорость. Дальше
OrbitGuard сам считает орбиту (RK45) и в каждой точке архива сравнивает
своё положение с архивным. Расхождение — это ошибка нашего прогноза.

**Без J2** — Земля как точечная масса. **С J2** — учтено сжатие Земли,
главное возмущение на низкой орбите. Видно, что без J2 ошибка за сутки
достигает сотен километров, а с J2 остаётся на уровне единиц километров.
Остаток — от упрощённой атмосферы и старших гармоник поля, которых в
модели нет.
"""


def data_files() -> list[pathlib.Path]:
    """OEM-файлы в папке data/.

    Returns:
        Пути, отсортированные по имени.
    """
    if not DATA_DIR.is_dir():
        return []
    return sorted(p for p in DATA_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() in OEM_SUFFIXES)


@st.cache_data(show_spinner=False)
def _load(path: str, mtime_s: float) -> archive.Ephemeris:
    """Читает файл; mtime_s сбрасывает кэш при замене файла.

    Args:
        path: Путь к файлу OEM.
        mtime_s: Время изменения файла, с.

    Returns:
        Эфемерида.
    """
    del mtime_s
    return archive.read_oem(path)


@st.cache_data(show_spinner=False)
def _compare(path: str, mtime_s: float, start_s: float,
             horizon_s: float) -> archive.Comparison:
    """Сверка с кэшем по файлу и интервалу.

    Args:
        path: Путь к файлу OEM.
        mtime_s: Время изменения файла, с.
        start_s: Начало сверки от первой точки файла, с.
        horizon_s: Длина сверки, с.

    Returns:
        Итог archive.compare со всеми наборами сил.
    """
    return archive.compare(_load(path, mtime_s), horizon_s=horizon_s,
                           start_s=start_s)


def _utc(moment: datetime.datetime) -> str:
    """Дата для подписей.

    Args:
        moment: Дата UTC.

    Returns:
        Текст «27.11.2026 12:00 UTC».
    """
    return f"{moment:%d.%m.%Y %H:%M} UTC"


def _km(value_m: float | None) -> str:
    """Ошибка для таблицы.

    Args:
        value_m: Ошибка, м, или None за пределами сверки.

    Returns:
        «0.57 км», «374.6 км» или «—».
    """
    if value_m is None:
        return "—"
    value_km = value_m / METERS_PER_KM
    return f"{value_km:.2f} км" if value_km < 100 else f"{value_km:.1f} км"


def _figure(result: archive.Comparison, labels: list[str]) -> go.Figure:
    """График ошибки в логарифмическом масштабе.

    Args:
        result: Итог сверки.
        labels: Наборы сил для показа.

    Returns:
        Фигура Plotly.
    """
    figure = go.Figure()
    for case in result.cases:
        if case.label not in labels:
            continue
        figure.add_scatter(
            x=case.t_s / SECONDS_PER_HOUR, y=case.error_m / METERS_PER_KM,
            mode="lines", name=CASE_NAMES.get(case.label, case.label))
    for maneuver in result.maneuvers:
        figure.add_vline(x=maneuver.t_s / SECONDS_PER_HOUR,
                         line_dash="dash", line_color="red")
    for t_s in archive.REPORT_TIMES_S:
        if t_s <= result.horizon_s + 1e-6:
            figure.add_vline(x=t_s / SECONDS_PER_HOUR, line_dash="dot",
                             line_color="gray")
    figure.update_layout(
        xaxis_title="Часы от начала сверки",
        yaxis_title="Ошибка положения, км (лог. шкала)",
        yaxis_type="log", height=460,
        legend={"orientation": "h", "y": 1.08},
        margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def _source(ephemeris: archive.Ephemeris) -> str:
    """Подпись источника данных.

    Args:
        ephemeris: Эфемерида из файла.

    Returns:
        Текст для st.caption.
    """
    origin = ephemeris.originator or "автор не указан"
    nasa = "NASA" in origin.upper()
    head = ("Открытый архив NASA: эфемерида МКС ISS.OEM_J2K_EPH "
            f"({origin})" if nasa else f"Архивная эфемерида ({origin})")
    created = (f", файл создан {ephemeris.creation_date[:16]} UTC"
               if ephemeris.creation_date else "")
    return (f"{head}{created}. Формат CCSDS OEM, система EME2000 "
            f"(= ECI-J2000 OrbitGuard). Данные в файле: "
            f"{_utc(ephemeris.epochs[0])} – {_utc(ephemeris.epochs[-1])}.")


def _show_table(result: archive.Comparison, labels: list[str]) -> None:
    """Таблица ошибок 1 ч / 6 ч / 24 ч и RMS.

    Args:
        result: Итог сверки.
        labels: Наборы сил для показа.
    """
    rows = []
    for case in result.cases:
        if case.label not in labels:
            continue
        row = {"Модель сил": CASE_NAMES.get(case.label, case.label)}
        for t_s in archive.REPORT_TIMES_S:
            row[f"{t_s / SECONDS_PER_HOUR:g} ч"] = _km(case.error_at(t_s))
        row["RMS за интервал"] = _km(case.rms_m)
        rows.append(row)
    st.table(rows)


def _show_maneuvers(result: archive.Comparison) -> None:
    """Предупреждение о манёврах внутри интервала.

    Args:
        result: Итог сверки.
    """
    if not result.maneuvers:
        st.caption("Манёвров внутри интервала не найдено (таблица событий "
                   "NASA и скачок большой полуоси > "
                   f"{archive.MANEUVER_DA_M:g} м).")
        return
    items = []
    for maneuver in result.maneuvers:
        moment = result.start + datetime.timedelta(seconds=maneuver.t_s)
        jump = ("" if math.isnan(maneuver.da_m)
                else f", Δa = {maneuver.da_m:+.0f} м")
        items.append(f"- {_utc(moment)} "
                     f"({maneuver.t_s / SECONDS_PER_HOUR:.1f} ч): "
                     f"{maneuver.source}{jump}")
    st.warning(
        "В интервале есть манёвр МКС (красная линия). NASA его учитывает, "
        "а наш прогноз — нет, поэтому ошибка после манёвра говорит не о "
        "точности модели сил. Сдвиньте начало сверки после манёвра.\n\n"
        + "\n".join(items))


def show_check() -> None:
    """Страница сверки прогноза с архивом NASA."""
    st.set_page_config(page_title="OrbitGuard · Проверка на реальных данных",
                       layout="wide")
    st.title("Проверка на реальных данных")
    st.markdown(INTRO)
    files = data_files()
    if not files:
        st.error(f"В папке {DATA_DIR.name}/ нет OEM-файлов (.txt, .oem).")
        return
    left, middle, right = st.columns([2, 1, 1])
    path = left.selectbox("Файл эфемериды МКС", files,
                          format_func=lambda p: p.name)
    mtime_s = path.stat().st_mtime
    try:
        ephemeris = _load(str(path), mtime_s)
    except (OSError, ValueError) as exc:
        st.error(f"Не удалось прочитать файл: {exc}")
        return
    span_h = float(ephemeris.t_s[-1]) / SECONDS_PER_HOUR
    start_h = middle.number_input(
        "Начало сверки, ч от начала файла", 0.0, max(span_h - 1, 0.0), 0.0,
        1.0)
    horizon_h = right.number_input("Длина сверки, ч", 1.0, 72.0, 24.0, 1.0)
    show_all = st.checkbox("Показать также атмосферу, Луну и Солнце")
    with st.spinner("Считаем орбиту и сравниваем с архивом…"):
        try:
            result = _compare(str(path), mtime_s,
                              start_h * SECONDS_PER_HOUR,
                              horizon_h * SECONDS_PER_HOUR)
        except (ValueError, models.PropagationError) as exc:
            st.error(f"Сверка не выполнена: {exc}")
            return
    labels = ([c.label for c in result.cases] if show_all
              else list(MAIN_CASES))
    st.caption(_source(ephemeris))
    st.markdown(f"**Период сверки:** {_utc(result.start)} – "
                f"{_utc(result.end)}, {len(result.cases[0].t_s)} точек "
                "архива.")
    st.plotly_chart(_figure(result, labels), use_container_width=True)
    _show_table(result, labels)
    _show_maneuvers(result)
    if ephemeris.mass_kg is None:
        st.caption("В файле нет MASS/DRAG_AREA/DRAG_COEFF, поэтому наборы с "
                   "атмосферой пропущены.")
    show_scenario(ephemeris, path)


def _pc_text(item: risk.Risk) -> str:
    """Pc с ошибкой оценки.

    Args:
        item: Риск одной траектории.

    Returns:
        Текст «1.1e-03 ± 2e-05».
    """
    return f"{item.pc:.1e} ± {item.pc_sigma:.0e}"


def _show_pc(run: Any) -> None:
    """Pc до и после манёвра по номинальным траекториям расчёта.

    Args:
        run: Результат app.calculate.
    """
    result = run.result
    if result.before is None or run.before is None or run.debris is None:
        return
    unc = risk.Uncertainty(hard_body_m=real_scenario.ISS_HARD_BODY_M,
                           samples=PC_SAMPLES)
    name = run.scenario.debris.name
    limit = run.scenario.safe_distance_m
    before = risk.monte_carlo(
        [risk.Pair(name, run.before, (), run.debris, result.before.closest)],
        unc, limit)
    columns = st.columns(2)
    columns[0].metric("Pc без манёвра", _pc_text(before))
    if run.after is not None and result.after is not None:
        after = risk.monte_carlo(
            [risk.Pair(name, run.after, (result.best,), run.debris,
                       result.after.closest)], unc, limit)
        columns[1].metric("Pc после манёвра", _pc_text(after))
    st.caption(
        f"Монте-Карло, {PC_SAMPLES:,} испытаний; σ положения 300 м по R, T, "
        f"N у обоих объектов на момент сближения, радиус МКС "
        f"{real_scenario.ISS_HARD_BODY_M:g} м. Порог NASA CARA — "
        f"Pc < {risk.CARA_PC_LIMIT:.0e}.".replace(",", " "))


def show_scenario(ephemeris: archive.Ephemeris, path: pathlib.Path) -> None:
    """Сценарий уклонения: МКС из файла и синтетический обломок.

    Args:
        ephemeris: Выбранная эфемерида.
        path: Её файл (ключ сохранённого расчёта).
    """
    st.divider()
    st.subheader("Сценарий уклонения на реальной орбите МКС")
    st.markdown(SCENARIO_INTRO)
    if ephemeris.mass_kg is None:
        st.info("Нужен файл с MASS, DRAG_AREA и DRAG_COEFF.")
        return
    left, middle, right = st.columns(3)
    tca_h = left.number_input("Сближение через, ч", 1.0, 3.5, 3.0, 0.5)
    miss = middle.number_input("Дистанция сближения, м", 10.0, 900.0,
                               100.0, 10.0)
    budget = right.number_input("Бюджет Δv, м/с", 0.05, 2.0, 0.5, 0.05)
    key = (path.name, tca_h, miss, budget)
    if st.button("Рассчитать сценарий", type="primary"):
        setup = real_scenario.Setup(
            tca_s=tca_h * SECONDS_PER_HOUR, miss_m=miss, dv_max_mps=budget,
            t_latest_s=max(tca_h - 1.0, 0.5) * SECONDS_PER_HOUR)
        with st.spinner("Строим обломок и ищем манёвр…"):
            try:
                scenario = real_scenario.build(ephemeris, setup)
                st.session_state["iss_run"] = (key, app.calculate(scenario))
            except (ValueError, models.PropagationError) as exc:
                st.error(f"Сценарий не рассчитан: {exc}")
                return
    saved = st.session_state.get("iss_run")
    if saved is None or saved[0] != key:
        st.caption("Нажмите «Рассчитать сценарий» (около 10–20 с).")
        return
    run = saved[1]
    st.info(f"Спутник — реальные данные NASA, МКС на "
            f"{_utc(run.scenario.epoch)}. Обломок — синтетические данные.")
    _show_pc(run)
    app.show_result(run)


show_check()
