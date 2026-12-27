"""Recovery tab: fit r on the first 70% of a noisy orbit, test on the rest."""
import numpy as np
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, Slider, Span, Label
from bokeh.plotting import figure

from module_theme import CONTROL_WIDTH, MAIN_HEIGHT, DIAGNOSTIC_HEIGHT, COLORS, section_label
from tabs.common import guarded, new_status


def recovery_tab_layout(engine, storage):
    """Build the recovery tab; return (layout, actions)."""
    r_true = Slider(start=1.5, end=4.0, value=3.9, step=0.01, title="True r", width=CONTROL_WIDTH)
    noise_sd = Slider(start=0.0001, end=0.1, value=0.01, step=0.0001, title="Noise sd", width=CONTROL_WIDTH)
    n_obs = Slider(start=50, end=1000, value=300, step=1, title="Observations", width=CONTROL_WIDTH)
    run = Button(label="Fit r", button_type="primary", width=CONTROL_WIDTH)
    status = new_status()

    main_src = ColumnDataSource(data={"n": [], "train": [], "test": [], "pred": [], "pred_n": []})
    sse_src = ColumnDataSource(data={"r": [], "sse": []})

    main = figure(height=MAIN_HEIGHT, sizing_mode="stretch_width",
                  title="Noisy observations and one-step prediction",
                  x_axis_label="n", y_axis_label="y (noisy) and x-hat (prediction)")
    main.scatter("n", "train", source=main_src, size=3, color=COLORS["train"], legend_label="train observations")
    main.scatter("n", "test", source=main_src, size=3, color=COLORS["validation"], legend_label="test observations")
    main.line("n", "pred", source=main_src, line_width=2, color=COLORS["prediction"], legend_label="prediction")
    main.legend.location = "top_left"

    sse = figure(height=DIAGNOSTIC_HEIGHT, sizing_mode="stretch_width",
                 title="SSE profile on the training block", x_axis_label="r",
                 y_axis_label="SSE", y_axis_type="log")
    sse.line("r", "sse", source=sse_src, line_width=2, color=COLORS["train"], legend_label="SSE profile")
    true_line = Span(location=3.9, dimension="height", line_color=COLORS["truth"],
                     line_dash="dashed", line_width=1)
    sse.add_layout(true_line)
    true_label = Label(x=3.9, y=1e-3, text="true r", text_color=COLORS["truth"],
                       x_offset=4, y_offset=0)
    sse.add_layout(true_label)
    sse.legend.location = "top_right"

    def _push(result):
        n = result["n"]
        cut = result["cut"]
        y = result["y"]
        # Prediction starts at n=1, so pad with nan at n=0 to keep all columns length n.
        pred = np.concatenate(([np.nan], np.asarray(result["pred"], dtype=float)))
        main_src.data = {
            "n": n,
            "train": np.where(n < cut, y, np.nan),
            "test": np.where(n >= cut, y, np.nan),
            "pred": pred,
            "pred_n": n,
        }
        sse_src.data = {"r": result["grid"], "sse": np.maximum(result["sse"], 1e-300)}
        true_line.location = float(result["r_true"])
        true_label.x = float(result["r_true"])

    def fit():
        result = guarded(status, lambda: engine.recovery(r_true.value, noise_sd.value, int(n_obs.value)))
        if result is not None:
            _push(result)
            storage["recovery"] = result
            if result["error"] > 0.05:
                status.text = f"<p>Estimate off by {result['error']:.3f} (held-out RMSE {result['rmse']:.4f}).</p>"

    def refresh():
        if "recovery" in storage:
            _push(storage["recovery"])

    run.on_click(fit)
    layout = row(
        column(r_true, noise_sd, n_obs, run, status, width=CONTROL_WIDTH),
        column(main, section_label("Fixed-point regimes (r below 3) are weakly identifiable; large noise biases the fit."),
               sse, sizing_mode="stretch_width"),
        sizing_mode="stretch_width",
    )
    return layout, {"fit": fit, "refresh": refresh}
