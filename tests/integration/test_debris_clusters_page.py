"""Проверка 3D-страницы скоплений на сохранённом снимке каталога."""

import json
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "views" / "debris_clusters.py"


def test_debris_clusters_page_updates_snapshot_and_envelopes():
    """График пересчитывает группы и даёт выключить оболочки."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("plotly")
    pytest.importorskip("sgp4")
    page = streamlit_testing.AppTest.from_file(str(PAGE)).run()
    assert not page.exception
    assert any("Групп: **5**" in item.value for item in page.markdown)
    charts = page.get("plotly_chart")
    assert len(charts) == 1
    traces = json.loads(charts[0].proto.spec)["data"]
    assert sum(trace["type"] == "surface" for trace in traces) == 5
    assert any(trace["name"].startswith("Вне групп")
               for trace in traces if trace["type"] == "scatter3d")

    page.slider[0].set_value(120).run()
    assert not page.exception
    assert any("Групп: **3**" in item.value for item in page.markdown)

    page.checkbox[0].uncheck().run()
    assert not page.exception
    traces = json.loads(page.get("plotly_chart")[0].proto.spec)["data"]
    assert traces and all(trace["type"] == "scatter3d" for trace in traces)
