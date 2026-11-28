"""Страница «Доп. функции»: скрининг демо-каталога через интерфейс."""

from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "pages" / "extra_features.py"


def test_extra_page_selects_maneuver_with_neighbors():
    """Кнопка запускает скрининг, показан манёвр и таблица соседей."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    page = streamlit_testing.AppTest.from_file(str(PAGE), default_timeout=300)
    page.run()
    assert not page.exception
    page.button[0].click().run()
    assert not page.exception
    assert "Выбран манёвр: 0.250 м/с" in page.success[0].value
    assert any("Без учёта соседей" in c.value for c in page.caption)
    assert len(page.dataframe) == 2
