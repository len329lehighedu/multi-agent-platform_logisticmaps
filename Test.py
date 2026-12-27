"""Entry point for the logistic map and chaos module."""
from bokeh.io import curdoc
from bokeh.models import Tabs, TabPanel

from module_theme import THEME
from engine.logistic import LogisticEngine
from tabs.bifurcation_tab import bifurcation_tab_layout
from tabs.lyapunov_tab import lyapunov_tab_layout
from tabs.recovery_tab import recovery_tab_layout
from tabs.forecast_tab import forecast_tab_layout


def build_app():
    """Create a fresh engine and storage per session and return the tabs."""
    engine = LogisticEngine()
    storage = {}
    bif_layout, bif_actions = bifurcation_tab_layout(engine, storage)
    lyap_layout, lyap_actions = lyapunov_tab_layout(engine, storage)
    rec_layout, rec_actions = recovery_tab_layout(engine, storage)
    fc_layout, fc_actions = forecast_tab_layout(engine, storage)
    return Tabs(tabs=[
        TabPanel(child=bif_layout, title="Bifurcation diagram"),
        TabPanel(child=lyap_layout, title="Lyapunov exponent"),
        TabPanel(child=rec_layout, title="Recover r from noisy data"),
        TabPanel(child=fc_layout, title="Forecast horizon"),
    ], sizing_mode="stretch_width")


curdoc().theme = THEME
curdoc().add_root(build_app())
