"""Страница «Доп. функции»: скрининг каталога и манёвр с учётом соседей.

Основной экран OrbitGuard (app.py) не меняется. Описание — docs/catalog.md.
"""

import json
import math
from pathlib import Path

import streamlit as st

from orbitguard import catalog as fleet
from orbitguard import models

CATALOG_PATH = Path(__file__).resolve().parents[1] / "catalogs" / "demo"
KIND_LABELS = {
    "debris": "обломок", "satellite": "спутник", "rocket_body": "ступень",
}
METERS_PER_KM = 1000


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
    along = next((c.rtn_mps[1] for c in checks
                  if c.impulse is impulse and c.rtn_mps), None)
    sign = "" if along is None else (" +T" if along > 0 else " −T")
    return f"{impulse.dv_mps:.3f} м/с{sign} при t = {impulse.t_s:g} с"


def show_catalog() -> None:
    """Прототип: скрининг каталога и выбор манёвра с учётом соседей."""
    st.set_page_config(page_title="OrbitGuard · Доп. функции", layout="wide")
    st.title("Доп. функции: скрининг каталога")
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
        "Высоты, км": (
            f"{row.band_km[0]:,.0f}–{row.band_km[1]:,.0f}"
            if all(map(math.isfinite, row.band_km)) else "незамкнутая"),
        "Минимум до": _fmt_m(row.before, radius),
        "Минимум после": _fmt_m(row.after, radius),
    } for row in result.rows], hide_index=True)

    rejected = [check for check in checks if not check.admissible]
    with st.expander(f"Отклонённые кандидаты: {len(rejected)}"):
        st.dataframe([{
            "Импульс": _fmt_impulse(check.impulse, checks),
            "Ближайший": check.worst_name or "—",
            "Минимум, м": _fmt_m(check.worst, radius),
            "Причина": check.reason,
        } for check in rejected], hide_index=True)
    st.download_button(
        "Скачать JSON-отчёт каталога",
        json.dumps(fleet.report(cat, result), ensure_ascii=False, indent=2,
                   allow_nan=False),
        file_name=f"{cat.name}-result.json", mime="application/json",
    )


show_catalog()
