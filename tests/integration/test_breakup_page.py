"""Проверка страницы прогноза разрушения на сохранённом снимке."""

import json
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "views" / "breakup_forecast.py"


def test_breakup_page_marks_synthetic_and_real_data():
    """Страница строит облако и подписывает синтетику и реальные данные."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("plotly")
    pytest.importorskip("sgp4")
    page = streamlit_testing.AppTest.from_file(
        str(PAGE), default_timeout=120).run()
    assert not page.exception
    metrics = {item.label: item.value for item in page.metric}
    assert int(metrics["Фрагментов ≥ 0.1 м"]) > 1000
    assert 0 < int(metrics["Остались на орбите"]) <= int(
        metrics["Из них Iridium 33"])
    names = [trace["name"] for chart in page.get("plotly_chart")
             for trace in json.loads(chart.proto.spec)["data"]]
    assert any(name.startswith("Синтетика NASA SBM") for name in names)
    assert any(name.startswith("Реальные (CelesTrak)") for name in names)

    page.radio[0].set_value("Взрыв").run()
    assert not page.exception
    assert not any("Столкновение" in item.value for item in page.markdown)
