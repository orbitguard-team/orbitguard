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
    assert page.success[0].value.startswith("Рекомендуем:")
    assert "0.100 м/с" in page.success[0].value
    assert any("Поиск в два этапа" in m.value for m in page.markdown)
    assert any("Другой момент" in m.value for m in page.markdown)
    assert any("Отбор объектов" in m.value for m in page.markdown)
    assert len(page.dataframe) == 2
    choices = page.dataframe[0].value
    assert (choices["Итог"] == "⭐ выбран").sum() == 1
    assert "Запас к порогу" in choices.columns
    assert "Когда" in choices.columns


def test_extra_page_estimates_collision_probability():
    """После подбора манёвра страница считает Pc и строит гистограмму."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    page = streamlit_testing.AppTest.from_file(str(PAGE), default_timeout=300)
    page.run()
    page.button[0].click().run()
    pc_button = next(b for b in page.button
                     if b.label == "Оценить вероятность столкновения")
    pc_button.click().run()
    assert not page.exception
    labels = [m.label for m in page.metric]
    assert labels == ["Pc без манёвра", "Pc после манёвра"]
    assert any("Pc <" in item.value
               for item in (*page.success, *page.warning))
