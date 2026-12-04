"""Сквозные проверки интерфейса на сценариях OrbitGuard."""

import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np

import pytest

from orbitguard.metrics import export_result_json


APP = Path(__file__).resolve().parents[2] / "app.py"


@pytest.fixture
def app():
    """Запускает интерфейс, если установлены зависимости UI.

    Returns:
        streamlit.testing.v1.AppTest: Состояние после первого рендера.
    """
    pytest.importorskip("plotly")
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    test = streamlit_testing.AppTest.from_file(str(APP), default_timeout=90)
    # Приветственное окно проверяется отдельно, здесь оно не мешает.
    test.session_state["welcome_shown"] = True
    return test.run()


def test_welcome_shown_once():
    """Окно с описанием открывается при первом заходе, затем нет."""
    pytest.importorskip("plotly")
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    test = streamlit_testing.AppTest.from_file(str(APP), default_timeout=90)
    test.run()
    assert not test.exception
    assert test.session_state["welcome_shown"]
    assert any("Что делает OrbitGuard" in item.value for item in test.markdown)
    test.run()
    assert not any("Что делает OrbitGuard" in item.value
                   for item in test.markdown)


@pytest.mark.parametrize(
    ("name", "status", "has_maneuver"),
    (
        ("Безопасный пролёт", "already_safe", False),
        ("Опасное сближение", "feasible", True),
        ("Позднее предупреждение", "no_feasible_candidate", False),
    ),
)
def test_calculated_scenarios(app, name, status, has_maneuver):
    """Рисует графики и экспортирует данные одного запуска."""
    app.selectbox[0].select(name)
    app.button[0].click().run()
    assert not app.exception
    run = app.session_state["run"]
    assert run.result.status.value == status
    assert (run.result.best is not None) is has_maneuver
    assert bool(app.success) is (status != "no_feasible_candidate")
    assert bool(app.warning) is (status == "no_feasible_candidate")
    distances, close_view, positions = [
        json.loads(chart.proto.spec) for chart in app.get("plotly_chart")
    ]
    assert positions["layout"]["scene"]["aspectmode"] == "data"
    names = {trace.get("name") for trace in positions["data"]}
    assert {"Земля", "Луна", "Спутник (масштаб увеличен)"} <= names
    assert any(trace["name"] == "Импульс" for trace in positions["data"]) is (
        has_maneuver
    )
    threshold = run.scenario.safe_distance_m
    if status == "no_feasible_candidate":
        threshold += run.scenario.numerics.distance_margin_m
        candidate = max(
            (item for item in run.result.candidates if item.after is not None),
            key=lambda item: (item.after.closest.distance_m,
                              -item.impulse.dv_mps),
        )
        best_distance = candidate.after.closest.distance_m
        metrics = {item.label: item.value for item in app.metric}
        assert metrics["Минимальная дистанция"] == f"{best_distance:.2f} м"
        assert metrics["Δv"] == f"{candidate.impulse.dv_mps:.4f} м/с"
        assert metrics["Момент импульса"] == f"{candidate.impulse.t_s:.2f} с"
        assert any(
            trace["name"] == "Лучший проверенный" for trace in distances["data"]
        )
        assert any(
            f"Требуется {threshold:g} м" in caption.value
            for caption in app.caption
        )
        assert run.result.after is None
    assert any(
        shape["y0"] == shape["y1"] == threshold
        for shape in distances["layout"]["shapes"]
    )
    assert close_view["layout"]["scene"]["aspectmode"] == "data"
    assert distances["layout"]["yaxis"]["title"]["text"].endswith(", м")
    minima = [
        trace["y"][0] for trace in distances["data"]
        if trace["mode"] == "markers+text"
    ]
    assert minima[0] == pytest.approx(run.result.before.closest.distance_m)
    if status == "no_feasible_candidate":
        assert minima[1] == pytest.approx(best_distance)
    assert len(app.get("table")) == 1
    if has_maneuver:
        assert distances["layout"]["yaxis"]["range"][1] < 10_000
        assert minima[1] == pytest.approx(run.result.after.closest.distance_m)
    assert len(app.get("download_button")) == 1
    report = json.loads(export_result_json(
        run.scenario, run.result, candidates=run.candidates,
        compute_time_s=run.elapsed_s,
    ))
    assert report["metrics"]["status"] == status
    assert report["scenario"]["horizon_s"] == run.scenario.horizon_s
    assert len(report["candidates"]) == len(run.candidates)


def test_settings_clear_old_result_and_report_errors(app):
    """Изменение силы и ошибочного ввода убирает результат."""
    app.selectbox[0].select("Безопасный пролёт")
    app.button[0].click().run()
    assert len(app.get("plotly_chart")) == 3
    j2 = app.checkbox(key="safe_flyby-j2")
    assert j2.value is True
    j2.uncheck().run()
    assert "run" not in app.session_state
    assert not app.get("download_button")
    app.button[0].click().run()
    assert not app.error
    assert not app.session_state["run"].result.forces.j2
    assert len(app.get("plotly_chart")) == 3
    app.checkbox(key="safe_flyby-j2").check()
    app.number_input(key="safe_flyby-budget").set_value(-1)
    app.button[0].click().run()
    assert "Проверьте настройки" in app.error[0].value
    assert not app.get("plotly_chart")


@pytest.mark.parametrize("velocity", ([0, 0, 0], [5.0, 0, 0]))
def test_satellite_model_without_tangential_velocity(velocity):
    """Модель спутника строится и при нулевой касательной скорости."""
    go = pytest.importorskip("plotly.graph_objects")
    pytest.importorskip("streamlit")
    module = run_path(str(APP))
    state = np.array([7e6, 0, 0, *velocity], dtype=float)
    trajectory = SimpleNamespace(state_at=lambda _t_s: state)
    figure = go.Figure()
    module["_add_satellite"](figure, trajectory, 0.0)
    for trace in figure.data:
        assert np.isfinite([trace.x, trace.y, trace.z]).all()


def test_trial_budget_preserves_original_result(app):
    """Подбирает вариант с большим лимитом отдельным расчётом."""
    app.selectbox[0].select("Опасное сближение").run()
    app.number_input(key="dangerous_feasible-budget").set_value(0.0)
    app.button[0].click().run()
    original = app.session_state["run"]
    assert original.result.status.value == "no_feasible_candidate"

    trial_field = next(
        field for field in app.number_input if "Пробный лимит" in field.label
    )
    trial_field.set_value(0.5)
    trial_button = next(
        button for button in app.button if button.label == "Проверить лимит"
    )
    trial_button.click().run()

    assert not app.exception
    assert app.session_state["run"] is original
    budget, result = app.session_state["budget_trial"]
    assert budget == 0.5 and result.status.value == "feasible"
    assert result.best.dv_mps > original.scenario.limits.dv_max_mps
    assert result.after.accepted
    assert not app.success
    app.number_input(key="dangerous_feasible-budget").set_value(0.2).run()
    assert "budget_trial" not in app.session_state
