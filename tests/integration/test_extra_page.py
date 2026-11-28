"""Страница «Доп. функции»: скрининг демо-каталога через интерфейс."""

from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "views" / "extra_features.py"


def test_extra_page_selects_maneuver_with_neighbors():
    """Кнопка запускает скрининг, показан манёвр и таблица соседей."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    page = streamlit_testing.AppTest.from_file(str(PAGE), default_timeout=300)
    page.run()
    assert not page.exception
    page.button[0].click().run()
    assert not page.exception
    assert "Рекомендуем: ускорить на 0.100 м/с" in page.success[0].value
    assert any("Поиск в два этапа" in m.value for m in page.markdown)
    assert any("Другой момент" in m.value for m in page.markdown)
    assert any("Отбор объектов" in m.value for m in page.markdown)
    assert len(page.dataframe) == 2
    choices = page.dataframe[0].value
    assert (choices["Итог"] == "⭐ выбран").sum() == 1\n    assert "Запас к порогу" in choices.columns\n    assert "Когда" in choices.columns
