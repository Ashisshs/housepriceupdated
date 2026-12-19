from streamlit.testing.v1 import AppTest

from src.config import ROOT


def run_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()


def test_changing_an_input_updates_the_estimate():
    app = run_app()
    assert not app.exception
    before = app.metric[0].value
    assert before.startswith("$")
    app.number_input(key="area_sqft").set_value(4000).run()
    assert not app.exception
    assert app.metric[0].value != before


def test_clearing_the_neighborhood_filter_is_handled():
    app = run_app()
    app.multiselect[0].set_value([]).run()
    assert not app.exception
