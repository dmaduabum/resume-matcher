from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parent.parent / "app.py")


def test_app_runs_with_samples_and_ranks_jobs():
    at = st_testing.AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("tfidf")
    at.sidebar.toggle[0].set_value(True)
    at.run()
    at.button[0].click()
    at.run()
    assert not at.exception
    titles = [s.value for s in at.subheader]
    assert "Ranking" in titles
    metrics = [m.value for m in at.metric]
    assert any(v.endswith("/100") for v in metrics)
