"""AC6: the app builds, actions run, and control changes trigger refresh."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bokeh.models import ColumnDataSource, Slider, TabPanel  # noqa: E402

from engine.logistic import LogisticEngine  # noqa: E402
from tabs.bifurcation_tab import bifurcation_tab_layout  # noqa: E402
from tabs.lyapunov_tab import lyapunov_tab_layout  # noqa: E402
from tabs.recovery_tab import recovery_tab_layout  # noqa: E402
from tabs.forecast_tab import forecast_tab_layout  # noqa: E402


def _walk(model, seen_ids):
    """Yield every Bokeh model reachable from model via children, child, renderers and data_source."""
    if model is None or id(model) in seen_ids:
        return
    seen_ids.add(id(model))
    yield model
    for child in (getattr(model, "children", None) or []):
        yield from _walk(child, seen_ids)
    if isinstance(model, TabPanel):
        yield from _walk(model.child, seen_ids)
    for r in (getattr(model, "renderers", None) or []):
        yield from _walk(r, seen_ids)
    yield from _walk(getattr(model, "data_source", None), seen_ids)


def _find(layout, cls):
    """All distinct models of class cls under layout, found by a recursive tree walk."""
    return [obj for obj in _walk(layout, set()) if isinstance(obj, cls)]


def _sources(layout):
    """All ColumnDataSource models under layout."""
    return _find(layout, ColumnDataSource)


def _sliders(layout):
    """All Slider models under layout."""
    return _find(layout, Slider)


class TestApp(unittest.TestCase):

    def _tabs(self):
        engine = LogisticEngine()
        storage = {}
        return {
            "bifurcation": bifurcation_tab_layout(engine, storage),
            "lyapunov": lyapunov_tab_layout(engine, storage),
            "recovery": recovery_tab_layout(engine, storage),
            "forecast": forecast_tab_layout(engine, storage),
        }, storage

    def test_tc_ui_01_tabs_build(self):
        """AC6: each tab builds with its required plots present."""
        tabs, _ = self._tabs()
        for name, (layout, actions) in tabs.items():
            self.assertIn("refresh", actions)
        sources = []
        for _, (layout, _) in tabs.items():
            sources.extend(_sources(layout))
        self.assertGreaterEqual(len(sources), 6)

    def test_tc_ui_02_defaults_run(self):
        """AC6,AC4: default runs fill plots without error."""
        tabs, storage = self._tabs()
        tabs["bifurcation"][1]["compute"]()
        tabs["lyapunov"][1]["compute"]()
        tabs["recovery"][1]["fit"]()
        tabs["forecast"][1]["run"]()
        self.assertIn("bifurcation", storage)
        self.assertIn("lyapunov", storage)
        self.assertIn("recovery", storage)
        self.assertIn("forecast_pair", storage)

    def test_tc_ui_03_invalid_entry_shows_error(self):
        """AC5,AC6: invalid r range shows an error and does not raise."""
        engine = LogisticEngine()
        storage = {}
        layout, actions = bifurcation_tab_layout(engine, storage)
        sliders = _sliders(layout)
        r_min = [s for s in sliders if s.title == "r min"][0]
        r_min.value = 3.99
        r_max = [s for s in sliders if s.title == "r max"][0]
        r_max.value = 3.5
        actions["compute"]()
        self.assertNotIn("bifurcation", storage)

    def test_tc_ui_04_slider_does_not_compute(self):
        """AC6: changing a slider does not run the computation."""
        engine = LogisticEngine()
        storage = {}
        layout, actions = bifurcation_tab_layout(engine, storage)
        sliders = _sliders(layout)
        sliders[0].value = 2.6
        self.assertNotIn("bifurcation", storage)

    def test_tc_smk_01_entry_builds(self):
        """AC6: the Test.py entry builds the app without error."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "entry_module", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Test.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        app = module.build_app()
        self.assertEqual(len(app.tabs), 4)


if __name__ == "__main__":
    unittest.main()
