"""Проверка страницы «Проверка на реальных данных» и tools/archive_compare."""

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = ROOT / "views" / "real_data_check.py"
sys.path.insert(0, str(ROOT / "tools"))


def test_real_data_page_shows_chart_and_table():
    """Страница строит лог-график без J2 / с J2 и таблицу 1/6/24 ч."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("plotly")
    page = streamlit_testing.AppTest.from_file(
        str(PAGE), default_timeout=120).run()
    assert not page.exception
    spec = json.loads(page.get("plotly_chart")[0].proto.spec)
    assert spec["layout"]["yaxis"]["type"] == "log"
    assert [trace["name"] for trace in spec["data"]] == ["без J2", "с J2"]
    table = page.table[0].value
    assert list(table.columns) == ["Модель сил", "1 ч", "6 ч", "24 ч",
                                   "RMS за интервал"]
    assert any("Открытый архив NASA" in item.value for item in page.caption)


def test_archive_compare_cli_prints_table(capsys, tmp_path):
    """Скрипт печатает таблицу и сохраняет JSON."""
    import archive_compare  # pylint: disable=import-outside-toplevel
    out = tmp_path / "out.json"
    code = archive_compare.main([
        str(ROOT / "data" / "iss_2026-11-27.txt"), "--hours", "1",
        "--json", str(out)])
    assert code == 0
    text = capsys.readouterr().out
    assert "+J2" in text and "1 ч, км" in text
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved[0]["cases"]["+J2"]["error_1h_m"] < 1000.0
