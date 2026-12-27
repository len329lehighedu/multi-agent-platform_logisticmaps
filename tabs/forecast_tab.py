"""Forecast horizon tab: time-averaged separation of two nearby orbits on a log scale."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Slider
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label
from engine.config import FORECAST_STEPS
from tabs.common import guarded, new_status


def forecast_tab_layout(engine, storage):
    """Build the forecast tab; return (layout, actions)."""
    r_fc = Slider(start=0.5, end=4.0, value=4.0, step=0.01, title="r", width=CONTROL_WIDTH)
    d0 = Slider(start=-12, end=-2, value=-10, step=0.1, title="log10 initial separation d0", width=CONTROL_WIDTH)
    run = Button(label="Run pair", button_type="primary", width=CONTROL_WIDTH)
    status = new_status()

    pair_src = ColumnDataSource(data={"n": [], "sep": [], "fit": []})
    ens_src = ColumnDataSource(data={"n": [], "mean": [], "lam": []})

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Separation of two orbits (time-averaged)", x_axis_label="iteration n",
                  y_axis_label="separation |x_n - x'_n|", y_axis_type="log")
    main.line("n", "sep", source=pair_src, line_width=2, color=COLORS["train"], legend_label="time-averaged separation")
    main.line("n", "fit", source=pair_src, line_width=2, line_dash="dashed",
              color=COLORS["prediction"], legend_label="fitted growth line")
    main.legend.location = "bottom_right"

    ens = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                 title="Ensemble mean of ln separation", x_axis_label="iteration n",
                 y_axis_label="mean ln separation")
    ens.line("n", "mean", source=ens_src, line_width=2, color=COLORS["train"], legend_label="ensemble mean")
    ens.line("n", "lam", source=ens_src, line_width=2, line_dash="dashed",
             color=COLORS["validation"], legend_label="lambda slope")
    ens.legend.location = "bottom_right"

    def _push_pair(result):
        n, sep, fit, horizon = result
        keep = n <= FORECAST_STEPS
        n_k = n[keep]
        sep_k = sep[keep]
        fit_k = fit[keep]
        # Anchor the growth line to the first separation so it starts where the trace starts.
        finite = np.isfinite(fit_k)
        if np.any(finite) and sep_k[0] > 0:
            first = np.argmax(finite)
            scale = sep_k[0] / fit_k[first] if fit_k[first] > 0 else 1.0
            fit_k = fit_k * scale
        pair_src.data = {"n": n_k, "sep": sep_k, "fit": fit_k}
        return horizon

    def _push_ens(result):
        n, log_sum, slope, lam = result
        ens_src.data = {"n": n, "mean": log_sum, "lam": lam * n}

    def run_pair():
        delta = 10.0 ** float(d0.value)
        result = guarded(status, lambda: engine.forecast(r_fc.value, delta))
        if result is not None:
            horizon = _push_pair(result)
            storage["forecast_pair"] = result
            if horizon is not None:
                status.text = f"<p>Separation reaches 0.1 at step {horizon}.</p>"

    def run_ens():
        delta = 10.0 ** float(d0.value)
        result = guarded(status, lambda: engine.ensemble(r_fc.value, delta))
        if result is not None:
            _push_ens(result)
            storage["forecast_ens"] = result

    def run_all():
        run_pair()
        run_ens()

    def refresh():
        if "forecast_pair" in storage:
            _push_pair(storage["forecast_pair"])
        if "forecast_ens" in storage:
            _push_ens(storage["forecast_ens"])

    run.on_click(run_all)
    layout = row(
        column(r_fc, d0, run, status, width=CONTROL_WIDTH),
        column(main, section_label("Smaller d0 extends the horizon; the ensemble slope matches lambda."),
               ens, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"run": run_all, "refresh": refresh}
