from streamlit.testing.v1 import AppTest

from src.etl.make_dataset import ROOT


def test_dashboard_does_not_require_a_running_api():
    dashboard = AppTest.from_file(str(ROOT / "src/dashboard/app.py"), default_timeout=35).run()
    assert not dashboard.exception
    assert not dashboard.error
    assert len(dashboard.metric) == 7
    dashboard.selectbox[0].select("Nairobi").run()
    assert dashboard.header[0].value == "Nairobi"
    dashboard.number_input[0].set_value(300).run()
    assert not dashboard.exception
    assert dashboard.number_input[0].value == 300
