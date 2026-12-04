"""Страница «Доп. функции»: скрининг каталога и манёвр с учётом соседей.

Основной экран OrbitGuard (app.py) не меняется. Описание — docs/catalog.md.
"""

import json
import math
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from orbitguard import catalog as fleet
from orbitguard import models
from orbitguard import probability as risk

CATALOG_PATH = Path(__file__).resolve().parents[1] / "catalogs" / "demo"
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


def _catalog_stamp() -> float:
    """Время изменения файлов каталога: ключ кеша, сбрасывается при сборке.

    Returns:
        Наибольшее mtime файлов каталога или 0, если папки нет.
    """
    try:
        return max(path.stat().st_mtime for path in CATALOG_PATH.iterdir())
    except (OSError, ValueError):
        return 0.0


@st.cache_resource(show_spinner=False)
def _load(stamp: float) -> fleet.Catalog:
    """Каталог, общий для всех посетителей.

    Args:
        stamp: Ключ версии каталога.

    Returns:
        Загруженный каталог.
    """
    del stamp
    return fleet.load_catalog(CATALOG_PATH)


@st.cache_resource(show_spinner=False, max_entries=2)
def _select(stamp: float) -> fleet.FleetResult:
    """Подбор манёвра по каталогу; считается один раз на версию каталога.

    Расчёт детерминирован, поэтому повторное нажатие и другие посетители
    получают тот же результат сразу.

    Args:
        stamp: Ключ версии каталога.

    Returns:
        Результат select_maneuver.
    """
    return fleet.select_maneuver(_load(stamp))


@st.cache_resource(show_spinner=False, max_entries=32)
def _assess(stamp: float, sigma_m: float, at_epoch: bool, hard_body_m: float,
            samples: int) -> risk.RiskReport:
    """Оценка Pc; генератор с фиксированным зерном, результат повторяем.

    Args:
        stamp: Ключ версии каталога.
        sigma_m: Ошибка положения 1σ по каждой оси, м.
        at_epoch: Ошибка задана на начало расчёта.
        hard_body_m: Сумма размеров объектов, м.
        samples: Число испытаний.

    Returns:
        Результат risk.assess.
    """
    unc = risk.Uncertainty((sigma_m,) * 3, (sigma_m,) * 3, at_epoch=at_epoch,
                           hard_body_m=hard_body_m, samples=samples)
    return risk.assess(_load(stamp), _select(stamp), unc)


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

SIGMA_CHOICES_M = (100, 300, 1000, 3000)
SAMPLE_CHOICES = (50_000, 200_000, 1_000_000)
RISK_INTRO = """
Минимальная дистанция выше считается по точно известным орбитам. На деле
положение каждого объекта известно с ошибкой: по архиву прогнозов около
0,3 км через 1 ч и 1–12 км через сутки. Поэтому разыгрываем много
случайных вариантов ошибок обоих объектов (метод Монте-Карло) и считаем:

* **Pc** — вероятность, что объекты сойдутся ближе суммы их размеров
  (столкновение), оценка Монте-Карло;
* **риск нарушения порога** — долю вариантов ближе порога безопасности.

Ориентир NASA CARA: манёвр нужен, если Pc ≥ 1·10⁻⁴. Если выбранный манёвр
этот порог не проходит, ищем самый дешёвый из безопасных вариантов, у
которого Pc ниже. Решение принимается с запасом в три стандартные ошибки
оценки; если Pc ближе к порогу, пишем, что при этом числе испытаний
различить нельзя.

Ошибка σ — заданное допущение, а не данные о реальных объектах: каталог
синтетический, поэтому Pc здесь — иллюстрация метода, а не прогноз.
"""


def _pc(value: float) -> str:
    """Вероятность в научной записи.

    Args:
        value: Вероятность.

    Returns:
        «1.05·10⁻³» как «1.05e-03».
    """
    return f"{value:.2e}"


def _risk_metric(column: Any, title: str, item: risk.Risk) -> None:
    """Pc, её ошибка и риск нарушения порога.

    Args:
        column: Колонка Streamlit.
        title: Заголовок.
        item: Риск.
    """
    column.metric(title, _pc(item.pc))
    column.caption(f"± {item.pc_sigma:.1e} (1σ оценки) · порог нарушен в "
                   f"{item.violation:.0%} испытаний")


def _histogram(report: risk.RiskReport, threshold_m: float) -> go.Figure:
    """Распределение минимального промаха до и после манёвра.

    Args:
        report: Результат risk.assess.
        threshold_m: Порог безопасности, м.

    Returns:
        Гистограмма Plotly.
    """
    figure = go.Figure()
    series = [("без манёвра", report.before)]
    if report.after is not None:
        series.append(("после манёвра", report.after))
    if report.alternative_risk is not None:
        series.append(("по правилу Pc", report.alternative_risk))
    for name, item in series:
        figure.add_trace(go.Histogram(x=item.miss_m, name=name, opacity=0.6,
                                      nbinsx=80))
    for value, label in ((report.uncertainty.hard_body_m, "столкновение"),
                         (threshold_m, "порог")):
        figure.add_vline(x=value, line_dash="dash", annotation_text=label)
    figure.update_layout(barmode="overlay", height=360,
                         xaxis_title="Промах до ближайшего объекта, м",
                         yaxis_title="Число испытаний",
                         margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def _alternative(report: risk.RiskReport) -> None:
    """Вывод по правилу Pc, если выбранный манёвр его не прошёл.

    Args:
        report: Результат risk.assess.
    """
    limit = report.pc_limit
    if report.alternative is not None:
        alt, alt_risk = report.alternative, report.alternative_risk
        st.warning(
            f"Выбранный манёвр не проходит Pc < {limit:g} с запасом. По "
            f"правилу Pc подходит Δv = {alt.dv_mps:.3f} м/с, "
            f"{_when(alt.t_s)}: Pc = {_pc(alt_risk.pc)} ± "
            f"{alt_risk.pc_sigma:.1e}.")
    else:
        st.warning(f"Ни один из {report.tried} проверенных безопасных "
                   f"вариантов не даёт Pc < {limit:g} с запасом.")


def _risk_section(cat: fleet.Catalog, stamp: float) -> None:
    """Оценка Pc методом Монте-Карло для угроз и выбранного манёвра.

    Args:
        cat: Каталог.
        stamp: Ключ версии каталога для кеша.
    """
    st.subheader("Вероятность столкновения (Монте-Карло)")
    with st.expander("Что здесь считается"):
        st.markdown(RISK_INTRO)
    left, middle, right = st.columns(3)
    sigma = left.select_slider("Ошибка положения 1σ, м", SIGMA_CHOICES_M,
                               value=300)
    at_epoch = middle.radio(
        "Ошибка задана", ("на момент сближения", "на начало расчёта"),
        help="На начало расчёта — ошибка растёт вдоль орбиты к моменту "
             "сближения.") == "на начало расчёта"
    hard_body = right.number_input("Сумма размеров объектов, м", 1.0, 50.0,
                                   20.0, step=1.0)
    samples = st.select_slider("Число испытаний", SAMPLE_CHOICES,
                               value=200_000, format_func=_num)
    if st.button("Оценить вероятность столкновения"):
        with st.spinner("Испытания Монте-Карло…"):
            try:
                st.session_state["risk"] = _assess(
                    stamp, float(sigma), at_epoch, float(hard_body), samples)
            except models.PropagationError as exc:
                st.error(f"Сбой распространения: {exc}")
                return
    report = st.session_state.get("risk")
    if report is None:
        return
    threshold = cat.base.safe_distance_m
    limit = report.pc_limit
    cols = st.columns(2)
    _risk_metric(cols[0], "Pc без манёвра", report.before)
    if report.after is not None:
        _risk_metric(cols[1], "Pc после манёвра", report.after)
        decision = risk.verdict(report.after, limit)
        if decision == "pass":
            st.success(f"Выбранный манёвр проходит критерий Pc < {limit:g}.")
        else:
            if decision == "unclear":
                st.info(f"Pc после манёвра неразличима с порогом {limit:g} "
                        f"при {_num(report.after.samples)} испытаниях: "
                        "увеличьте число испытаний.")
            _alternative(report)
    st.plotly_chart(_histogram(report, threshold), use_container_width=True)
    st.caption(
        f"{_num(report.before.samples)} испытаний, ошибка {_num(sigma)} м "
        "по каждой оси у обоих объектов. Учтены объекты из таблицы выше. "
        "Pc — условный Монте-Карло: ошибка спутника разыгрывается, по "
        "ошибке объекта вероятность попадания считается точно. Прямой "
        f"подсчёт попаданий: {report.before.hits} без манёвра.")
    st.download_button(
        "Скачать JSON с оценкой Pc",
        json.dumps(risk.to_dict(report), ensure_ascii=False, indent=2,
                   allow_nan=False),
        file_name=f"{cat.name}-pc.json", mime="application/json")


def show_catalog() -> None:
    """Прототип: скрининг каталога и выбор манёвра с учётом соседей."""
    st.set_page_config(page_title="OrbitGuard · Доп. функции", layout="wide")
    st.title("Доп. функции: проверка по всему каталогу")
    with st.expander("Как это работает", expanded=True):
        st.markdown(INTRO)
    stamp = _catalog_stamp()
    try:
        cat = _load(stamp)
    except (ValueError, OSError, KeyError) as exc:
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
            st.session_state["fleet"] = _select(stamp)
        st.session_state.pop("risk", None)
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
    if result.status is not models.Status.PROPAGATION_FAILED:
        _risk_section(cat, stamp)


show_catalog()
