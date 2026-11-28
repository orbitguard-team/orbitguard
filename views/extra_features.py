"""Страница «Доп. функции»: скрининг каталога и манёвр с учётом соседей.

Основной экран OrbitGuard (app.py) не меняется. Описание — docs/catalog.md.
"""

import json
import math
import sqlite3
from pathlib import Path

import streamlit as st

from orbitguard import catalog as fleet
from orbitguard import models

CATALOG_PATH = (Path(__file__).resolve().parents[1] / "catalogs" / "demo"
                / "catalog.sqlite3")
KIND_LABELS = {
    "debris": "обломок", "satellite": "спутник", "rocket_body": "ступень",
}
METERS_PER_KM = 1000
SECONDS_PER_MINUTE = 60
INTRO = """
**Что делает эта страница.** Спутник один, а вокруг — каталог из тысяч
объектов. Расчёт идёт в три шага:

1. **Отсев по высоте.** Объекты, которые летают выше или ниже спутника,
   встретиться с ним не могут, их отбрасываем сразу.
2. **Быстрая проверка.** Оставшиеся грубо считаем на весь горизонт расчёта и
   находим тех, кто подходит ближе нескольких километров.
3. **Точный расчёт и выбор манёвра.** Для этих объектов считаем точную
   траекторию. Перебираем варианты манёвра и отбрасываем те, после
   которых спутник окажется ближе порога к **любому** объекту. Из
   оставшихся берём самый дешёвый по топливу (Δv).

**Поиск манёвра в два этапа.** Сначала грубо перебираем всё окно
манёвра с шагом 15 минут. Потом берём три самых удачных варианта и
уточняем вокруг них с шагом 1 минута: пробуем чуть меньший импульс или,
если безопасных вариантов не нашлось, чуть больший. Так находим выгодный
момент без перебора каждой секунды.

**Направление импульса:** «разгон» (+T) — толчок вперёд по ходу движения,
орбита поднимается; «торможение» (−T) — толчок назад, орбита опускается.
"""


def _num(value: float) -> str:
    """Целое число с пробелами между тысячами.

    Args:
        value: Число.

    Returns:
        Текст вида «100 003».
    """
    return f"{value:,.0f}".replace(",", " ")


def _distance(approach: models.Approach | None, radius_m: float) -> str:
    """Дистанция для таблицы.

    Args:
        approach: Точное сближение или None, если объект дальше радиуса.
        radius_m: Радиус быстрой проверки, м.

    Returns:
        «1 716 м» или «дальше 6 км».
    """
    if approach is None:
        return f"дальше {radius_m / METERS_PER_KM:g} км"
    return f"{_num(approach.distance_m)} м"


def _when(t_s: float) -> str:
    """Момент импульса понятным текстом.

    Args:
        t_s: Секунды от начала расчёта.

    Returns:
        «сразу» или «через 1 ч 15 мин».
    """
    minutes = round(t_s / SECONDS_PER_MINUTE)
    if minutes == 0:
        return "сразу"
    hours, rest = divmod(minutes, 60)
    return "через " + (f"{hours} ч {rest} мин" if hours else f"{rest} мин")


def _direction(check: fleet.CandidateCheck | None) -> str:
    """Направление импульса словами.

    Args:
        check: Проверенный кандидат с компонентами RTN.

    Returns:
        «разгон (+T)», «торможение (−T)» или «—».
    """
    if check is None or not check.rtn_mps:
        return "—"
    return "разгон (+T)" if check.rtn_mps[1] > 0 else "торможение (−T)"


def _verdict(check: fleet.CandidateCheck, best: models.Impulse | None,
             threshold_m: float) -> tuple[str, str]:
    """Итог и объяснение для строки таблицы манёвров.

    Args:
        check: Проверенный кандидат.
        best: Выбранный импульс.
        threshold_m: Порог безопасности, м.

    Returns:
        (итог, пояснение).
    """
    if check.impulse is best:
        return "★ выбран", "самый дешёвый из безопасных"
    if check.admissible:
        return "безопасен", "дороже выбранного"
    reasons = {
        "Исходная угроза не устранена":
            f"угроза остаётся ближе {_num(threshold_m)} м",
        "Новое сближение с соседом":
            f"новый объект ближе {_num(threshold_m)} м",
    }
    return "отклонён", reasons.get(check.reason, check.reason)


def _decision(result: fleet.FleetResult, threshold_m: float) -> None:
    """Главный вывод: какой манёвр и почему.

    Args:
        result: Результат select_maneuver.
        threshold_m: Порог безопасности, м.
    """
    status = models.Status
    by_impulse = {id(c.impulse): c for c in result.checks}
    if result.status is status.ALREADY_SAFE:
        st.success("Манёвр не нужен: ни один объект не подходит ближе "
                   f"{_num(threshold_m)} м.")
        return
    if result.status is status.PROPAGATION_FAILED:
        st.error(result.message)
        return
    threats = ", ".join(f"«{name}»" for name in result.threats)
    st.markdown(f"**Угроза:** {threats} подходит ближе порога "
                f"{_num(threshold_m)} м.")
    if result.status is status.NO_FEASIBLE_CANDIDATE:
        st.warning("Ни один из проверенных манёвров не безопасен: каждый "
                   "оставляет сближение ближе порога. Причины — в таблице.")
        return
    best = by_impulse[id(result.best)]
    safe = sum(c.admissible for c in result.checks)
    st.success(
        f"**Рекомендуемый манёвр:** Δv = {result.best.dv_mps:.3f} м/с, "
        f"{_direction(best)}, {_when(result.best.t_s)}. "
        f"Это самый дешёвый из {safe} безопасных вариантов "
        f"(проверено {len(result.checks)})."
    )
    naive = result.naive
    if naive is not None and naive is not result.best:
        cheap = by_impulse[id(naive)]
        st.info(
            f"Если смотреть только на угрозу, выбрали бы {naive.dv_mps:.3f} м/с"
            f", {_direction(cheap)}, {_when(naive.t_s)}. Но тогда спутник "
            f"подойдёт к «{cheap.worst_name}» на "
            f"{_num(cheap.worst.distance_m)} м. Поэтому он отклонён."
        )


def _stages(result: fleet.FleetResult) -> None:
    """Сводка двухэтапного поиска.

    Args:
        result: Результат select_maneuver.
    """
    coarse = [c for c in result.checks if c.stage == "грубая сетка"]
    fine = [c for c in result.checks if c.stage == "уточнение"]
    if not coarse:
        return
    text = (f"**Поиск в два этапа:** грубая сетка — {len(coarse)} вариантов "
            f"(шаг {fleet.COARSE_STEP_S / SECONDS_PER_MINUTE:g} мин), "
            f"уточнение — {len(fine)} (шаг "
            f"{fleet.FINE_STEP_S / SECONDS_PER_MINUTE:g} мин).")
    chosen = next((c for c in result.checks if c.impulse is result.best),
                  None)
    if chosen is not None:
        text += (" Выбранный вариант найден на этапе "
                 f"«{chosen.stage}».")
    st.markdown(text)


def _funnel(stats: fleet.Stats, threats: int) -> None:
    """Воронка отбора одной строкой без обрезания чисел.

    Args:
        stats: Счётчики скрининга.
        threats: Число угроз.
    """
    radius = stats.screen_radius_m / METERS_PER_KM
    st.markdown(
        f"**Отбор объектов:** {_num(stats.total)} в каталоге → "
        f"{_num(stats.after_altitude)} на тех же высотах → "
        f"{_num(stats.flagged)} ближе {radius:g} км → "
        f"опасных: **{threats}**."
    )


def show_catalog() -> None:
    """Прототип: скрининг каталога и выбор манёвра с учётом соседей."""
    st.set_page_config(page_title="OrbitGuard · Доп. функции", layout="wide")
    st.title("Доп. функции: проверка по всему каталогу")
    with st.expander("Как это работает", expanded=True):
        st.markdown(INTRO)
    try:
        cat = fleet.load_catalog_sqlite(CATALOG_PATH)
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        st.error(f"Не удалось загрузить каталог: {exc}")
        return
    base = cat.base
    threshold = base.safe_distance_m
    st.caption(
        f"Каталог «{cat.name}»: {_num(len(cat.ids))} объектов (синтетические "
        f"данные) · порог {_num(threshold)} м · горизонт "
        f"{base.horizon_s / 3600:g} ч"
    )
    if st.button("Проверить каталог и подобрать манёвр", type="primary"):
        with st.spinner("Отсев по высоте, быстрая проверка и перебор "
                        "манёвров…"):
            st.session_state["fleet"] = fleet.select_maneuver(cat)
    result = st.session_state.get("fleet")
    if result is None:
        return

    radius = result.stats.screen_radius_m if result.stats else 0.0
    if result.stats is not None:
        _funnel(result.stats, len(result.threats))
    _decision(result, threshold)
    _stages(result)

    if result.checks:
        st.subheader("Все проверенные манёвры")
        st.caption("Отсортированы по Δv. Безопасный — после манёвра ни один "
                   "объект не подходит ближе порога.")
        rows = []
        for check in sorted(result.checks,
                            key=lambda c: (c.impulse.dv_mps, c.impulse.t_s)):
            verdict, why = _verdict(check, result.best, threshold)
            rows.append({
                "Итог": verdict, "Этап": check.stage,
                "Δv, м/с": f"{check.impulse.dv_mps:.3f}",
                "Направление": _direction(check),
                "Когда": _when(check.impulse.t_s),
                "Ближайший объект": (
                    f"{check.worst_name}, {_distance(check.worst, radius)}"
                    if check.worst_name else _distance(check.worst, radius)),
                "Пояснение": why,
            })
        st.dataframe(rows, hide_index=True,
                     height=min(36 * (len(rows) + 1) + 3, 600))

    st.subheader("Объекты рядом со спутником")
    st.caption(f"Точное минимальное расстояние за {base.horizon_s / 3600:g} ч"
               f" без манёвра и после выбранного манёвра. «Дальше "
               f"{radius / METERS_PER_KM:g} км» — объект не прошёл быструю "
               "проверку, точно не считался.")
    st.dataframe([{
        "Объект": row.name,
        "Тип": KIND_LABELS.get(row.kind, row.kind),
        "Высоты орбиты, км": (
            f"{_num(row.band_km[0])}–{_num(row.band_km[1])}"
            if all(map(math.isfinite, row.band_km)) else "незамкнутая"),
        "Без манёвра": _distance(row.before, radius),
        "После манёвра": _distance(row.after, radius),
        "Опасен": ("да, до манёвра" if row.before
                   and row.before.distance_m < threshold else "нет"),
    } for row in result.rows], hide_index=True)
    st.download_button(
        "Скачать JSON-отчёт",
        json.dumps(fleet.report(cat, result), ensure_ascii=False, indent=2,
                   allow_nan=False),
        file_name=f"{cat.name}-result.json", mime="application/json",
    )


show_catalog()
