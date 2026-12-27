"""Bifurcation diagram tab: attractor against r, computed on button press."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, COLORS, section_label
from tabs.common import guarded, new_status


def bifurcation_tab_layout(engine, storage):
    """Build the bifurcation tab; return (layout, actions)."""
    r_min = Slider(start=0.0, end=3.99, value=2.5, step=0.01, title="r min", sizing_mode="stretch_width")
    r_max = Slider(start=0.01, end=4.0, value=4.0, step=0.01, title="r max", sizing_mode="stretch_width")
    run = Button(label="Compute diagram", button_type="primary", sizing_mode="stretch_width")
    status = new_status()
    source = ColumnDataSource(data={"r": [], "x": []})

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Attractor against r", x_axis_label="r", y_axis_label="x (attractor)")
    plot.scatter("r", "x", source=source, size=1, color=COLORS["train"], alpha=0.5,
                 legend_label="attractor points")
    plot.legend.location = "top_left"

    def _push(result):
        r_rep, x_att = result
        source.data = {"r": r_rep, "x": x_att}

    def compute():
        result = guarded(status, lambda: engine.bifurcation(r_min.value, r_max.value))
        if result is not None:
            _push(result)
            storage["bifurcation"] = result

    def refresh():
        if "bifurcation" in storage:
            _push(storage["bifurcation"])

    run.on_click(compute)
    layout = row(
        column(r_min, r_max, run, status, width=CONTROL_WIDTH, sizing_mode="stretch_width"),
        column(plot, section_label("Read the split near r = 3 and the chaotic band near r = 4."),
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"compute": compute, "refresh": refresh}
