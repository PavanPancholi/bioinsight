from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parents[1] / "dashboard" / "app.py")


@pytest.mark.parametrize("page", ["Analyse a dataset", "Model results", "Predict"])
def test_every_page_renders(page):
    app = testing.AppTest.from_file(APP, default_timeout=180).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error
