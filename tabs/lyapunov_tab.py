"""Lyapunov exponent tab: lambda against r with a zero line, on button press."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Slider, Span
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, COLORS, section_label
from tabs.common import guarded, new_status


def lyapunov_tab_layout(engine, storage):
    """Build the Lyapunov tab; return (layout, actions)."""
    r_min = Slider(start=0.0, end=3.99, value=2.5, step=0.01, title="r min", width=CONTROL_WIDTH)
    r_max = Slider(start=0.01, end=4.0, value=4.0, step=0.01, title="r max", width=CONTROL_WIDTH)
    run = Button(label="Compute exponent", button_type="primary", width=CONTROL_WIDTH)
    status = new_status()
    source = ColumnDataSource(data={"r": [], "lambda": []})

    plot = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Lyapunov exponent against r", x_axis_label="r", y_axis_label="lambda")
    plot.line("r", "lambda", source=source, line_width=2, color=COLORS["train"],
              legend_label="lambda(r)")
    plot.add_layout(Span(location=0.0, dimension="width", line_color=COLORS["validation"],
                         line_dash="dashed", line_width=1))
    plot.legend.location = "top_left"

    def _push(result):
        r, lam = result
        source.data = {"r": r, "lambda": lam}

    def compute():
        result = guarded(status, lambda: engine.lyapunov(r_min.value, r_max.value))
        if result is not None:
            _push(result)
            storage["lyapunov"] = result

    def refresh():
        if "lyapunov" in storage:
            _push(storage["lyapunov"])

    run.on_click(compute)
    layout = row(
        column(r_min, r_max, run, status, width=CONTROL_WIDTH),
        column(plot, section_label("Negative lambda settles; positive lambda is chaotic."),
               sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"compute": compute, "refresh": refresh}
