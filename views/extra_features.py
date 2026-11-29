"""Страница «Доп. функции»: скрининг каталога и манёвр с учётом соседей.

Основной экран OrbitGuard (app.py) не меняется. Описание — docs/catalog.md.
"""

import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from orbitguard import catalog as fleet
from orbitguard import models
from orbitguard import probability as risk

CATALOG_PATH = Path(__file__).resolve().parents[1] / "catalogs" / "demo"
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
    return "ускорить" if check.rtn_mps[1] > 0 else "замедлить"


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
        return "⭐ выбран", "наименьшая поправка среди безопасных"
    if check.admissible:
        return "✅ подходит", "требует большей поправки скорости"
    reasons = {
        "Исходная угроза не устранена":
            f"угроза остаётся ближе {_num(threshold_m)} м",
        "Новое сближение с соседом":
            f"новый объект ближе {_num(threshold_m)} м",
    }
    return "❌ опасно", reasons.get(check.reason, check.reason)


def _candidate_distance(check: fleet.CandidateCheck,
                        radius_m: float) -> float:
    """Возвращает расстояние до ближайшего объекта или радиус отбора.

    Args:
        check: Рассчитанный вариант манёвра.
        radius_m: Радиус точной проверки в метрах.

    Returns:
        Минимальная дистанция в метрах или радиус, если объект не найден.
    """
    return check.worst.distance_m if check.worst is not None else radius_m


def _margin(approach: models.Approach | None, radius_m: float,
            threshold_m: float) -> str:
    """Форматирует запас дистанции до заданного порога.

    Args:
        approach: Минимальное сближение или None за радиусом проверки.
        radius_m: Радиус точной проверки в метрах.
        threshold_m: Минимальная безопасная дистанция в метрах.

    Returns:
        Запас в метрах или нижняя граница за радиусом проверки.
    """
    if approach is None:
        return f"> {_num(radius_m - threshold_m)} м"
    margin_value = approach.distance_m - threshold_m
    return f"{margin_value:+,.0f} м".replace(",", " ")


def _candidate_summary(check: fleet.CandidateCheck, radius_m: float,
                       threshold_m: float) -> str:
    """Формирует короткое описание проверенного варианта.

    Args:
        check: Рассчитанный вариант манёвра.
        radius_m: Радиус точной проверки в метрах.
        threshold_m: Минимальная безопасная дистанция в метрах.

    Returns:
        Δv, ближайшая дистанция и запас до порога в понятном виде.
    """
    distance = _distance(check.worst, radius_m)
    margin = _margin(check.worst, radius_m, threshold_m)
    return (f"Δv {check.impulse.dv_mps:.3f} м/с · "
            f"расстояние {distance} · запас {margin}")


def _decision(result: fleet.FleetResult, threshold_m: float,
              radius_m: float) -> None:
    """Показывает итог и несколько показательных вариантов.

    Args:
        result: Результат поиска манёвра для каталога.
        threshold_m: Минимальная безопасная дистанция в метрах.
        radius_m: Радиус точной проверки объектов в метрах.
    """
    status = models.Status
    by_impulse = {id(check.impulse): check for check in result.checks}
    if result.status is status.ALREADY_SAFE:
        st.success("Манёвр не нужен: ни один объект не подходит ближе "
                   f"{_num(threshold_m)} м.")
        return
    if result.status is status.PROPAGATION_FAILED:
        st.error(result.message)
        return

    threats = ", ".join(f"«{name}»" for name in result.threats)
    st.markdown(f"**Опасное сближение:** {threats} подходит ближе "
                f"заданного порога {_num(threshold_m)} м.")
    if result.status is status.NO_FEASIBLE_CANDIDATE:
        st.error("Подходящий манёвр среди проверенных вариантов не найден.")
        closest = max(result.checks,
                      key=lambda check: _candidate_distance(check, radius_m),
                      default=None)
        if closest is not None:
            st.info("Ближайший к решению вариант всё ещё опасен: "
                    f"{_candidate_summary(closest, radius_m, threshold_m)}.")
        return

    best = by_impulse[id(result.best)]
    st.success(
        f"Рекомендуем: {_direction(best)} на "
        f"{result.best.dv_mps:.3f} м/с, {_when(result.best.t_s)}. "
        f"Ближайший объект после манёвра: {_distance(best.worst, radius_m)}."
    )
    st.caption(
        "Программа сначала отбирает варианты, выдерживающие порог, затем "
        "выбирает наименьшую Δv среди проверенных. Δv — величина изменения "
        "скорости, не цена в рублях."
    )

    best_distance = _candidate_distance(best, radius_m)
    alternatives = [
        check for check in result.checks
        if check.admissible and check.impulse is not result.best
    ]
    more_clearance = max(
        (check for check in alternatives
         if _candidate_distance(check, radius_m) > best_distance),
        key=lambda check: (
            _candidate_distance(check, radius_m),
            -check.impulse.dv_mps,
        ),
        default=None,
    )
    excluded = {id(best.impulse)}
    if more_clearance is not None:
        excluded.add(id(more_clearance.impulse))
    later_or_earlier = min(
        (check for check in alternatives
         if id(check.impulse) not in excluded
         and abs(check.impulse.t_s - result.best.t_s) >= 15 * 60),
        key=lambda check: (
            check.impulse.dv_mps,
            -_candidate_distance(check, radius_m),
            check.impulse.t_s,
        ),
        default=None,
    )

    columns = st.columns(3)
    options = [
        ("Рекомендуемый", best, "Минимальная Δv среди безопасных вариантов."),
        ("Больше запас", more_clearance,
         "Расстояние больше, но потребуется большая Δv."),
        ("Другой момент", later_or_earlier,
         "Безопасный вариант с манёвром в другое время."),
    ]
    for column, (title, check, note) in zip(columns, options):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if check is None:
                    st.caption("Такого варианта среди проверенных нет.")
                    continue
                if title == "Рекомендуемый":
                    st.success(_candidate_summary(
                        check, radius_m, threshold_m))
                else:
                    st.info(_candidate_summary(
                        check, radius_m, threshold_m))
                st.caption(
                    f"{_direction(check)} · {_when(check.impulse.t_s)}. {note}"
                )

    cheaper = max(
        (check for check in result.checks
         if not check.admissible
         and check.impulse.dv_mps < result.best.dv_mps),
        key=lambda check: check.impulse.dv_mps, default=None)
    if cheaper is not None:
        reason = (
            "Исходная угроза остаётся."
            if cheaper.worst_name in result.threats
            else "Возникает новое опасное сближение."
        )
        st.warning(
            f"Вариант с меньшей поправкой скорости не подошёл: "
            f"{_candidate_summary(cheaper, radius_m, threshold_m)}. {reason}"
        )

    naive = result.naive
    if naive is not None and naive is not result.best:
        cheap = by_impulse[id(naive)]
        st.caption(
            f"Если учитывать только исходную угрозу, подошёл бы вариант "
            f"{naive.dv_mps:.3f} м/с. Но он создаёт сближение с "
            f"«{cheap.worst_name}» на {_num(cheap.worst.distance_m)} м."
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


def _risk_section(cat: fleet.Catalog, result: fleet.FleetResult) -> None:
    """Оценка Pc методом Монте-Карло для угроз и выбранного манёвра.

    Args:
        cat: Каталог.
        result: Результат select_maneuver.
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
        unc = risk.Uncertainty((float(sigma),) * 3, (float(sigma),) * 3,
                               at_epoch=at_epoch, hard_body_m=hard_body,
                               samples=samples)
        with st.spinner("Испытания Монте-Карло…"):
            try:
                st.session_state["risk"] = risk.assess(cat, result, unc)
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
    """Прототип скрининга каталога и выбора манёвра."""
    st.set_page_config(
        page_title="OrbitGuard · Проверка манёвра",
        layout="wide",
    )
    st.title("Проверка манёвра среди других объектов")
    st.caption(
        "Сравните варианты изменения скорости и проверьте, не останется ли "
        "опасное сближение и не появится ли новое."
    )
    with st.expander("Как устроен расчёт", expanded=False):
        st.markdown(INTRO)
    try:
        cat = fleet.load_catalog(CATALOG_PATH)
    except (ValueError, OSError, KeyError) as exc:
        st.error(f"Не удалось загрузить каталог: {exc}")
        return

    base = cat.base
    threshold = base.safe_distance_m
    st.caption(
        f"Демонстрационный синтетический каталог · {_num(len(cat.ids))} "
        f"объектов · порог {_num(threshold)} м · горизонт "
        f"{base.horizon_s / 3600:g} ч"
    )
    if st.button("Проверить и подобрать манёвр", type="primary"):
        with st.spinner("Проверяем сближения и варианты манёвра…"):
            st.session_state["fleet"] = fleet.select_maneuver(cat)
        st.session_state.pop("risk", None)
    result = st.session_state.get("fleet")
    if result is None:
        return

    radius = result.stats.screen_radius_m if result.stats else 0.0
    if result.stats is not None:
        _funnel(result.stats, len(result.threats))
    _decision(result, threshold, radius)
    _stages(result)

    if result.checks:
        with st.expander(
                f"Все проверенные варианты манёвра · {len(result.checks)}",
                expanded=False):
            st.caption(
                "Сначала показан выбранный вариант, затем остальные "
                "безопасные и опасные варианты."
            )
            rows = []
            ordered = sorted(
                result.checks,
                key=lambda check: (
                    0 if check.impulse is result.best else
                    1 if check.admissible else 2,
                    check.impulse.dv_mps,
                    -_candidate_distance(check, radius),
                    check.impulse.t_s,
                ),
            )
            for check in ordered:
                verdict, why = _verdict(check, result.best, threshold)
                margin = _margin(check.worst, radius, threshold)
                rows.append({
                    "Итог": verdict,
                    "Δv, м/с": f"{check.impulse.dv_mps:.3f}",
                    "Когда": _when(check.impulse.t_s),
                    "Мин. расстояние": _distance(check.worst, radius),
                    "Запас к порогу": margin,
                    "Объект": check.worst_name or "Дальше радиуса проверки",
                    "Почему": why,
                    "Этап": check.stage,
                })
            st.dataframe(
                rows, hide_index=True,
                height=min(36 * (len(rows) + 1) + 3, 600)
            )

    with st.expander("Объекты, прошедшие точную проверку", expanded=False):
        st.caption(
            f"Минимальное расстояние за {base.horizon_s / 3600:g} ч до и "
            f"после манёвра. Объекты дальше {radius / METERS_PER_KM:g} км "
            "не попали в точную проверку."
        )
        st.dataframe([{
            "Объект": row.name,
            "До манёвра": _distance(row.before, radius),
            "После манёвра": _distance(row.after, radius),
            "Порог после манёвра": (
                "не оценено: манёвр не найден" if result.best is None
                else "вне точной проверки" if row.after is None
                else "да" if row.after.distance_m >= threshold else "нет"),
        } for row in result.rows], hide_index=True)

    st.download_button(
        "Скачать подробный JSON-отчёт",
        json.dumps(fleet.report(cat, result), ensure_ascii=False, indent=2,
                   allow_nan=False),
        file_name=f"{cat.name}-result.json", mime="application/json",
    )
    if result.status is not models.Status.PROPAGATION_FAILED:
        _risk_section(cat, result)


show_catalog()
