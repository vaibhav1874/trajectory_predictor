"""Run with python -m streamlit run app.py"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
STEPS = 10
st.set_page_config(page_title="Trajectory predictor", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Loading the LSTM and scaler…")
def load_assets():
    from tensorflow.keras.models import load_model

    # Accept either the uploaded name or the original notebook filename.
    path = ROOT / "trajectory_lstm_model (1).h5"
    if not path.exists():
        path = ROOT / "trajectory_lstm_model.h5"
    model = load_model(path, compile=False)
    # Only load your own trusted pickle. The web form accepts CSV files only.
    with (ROOT / "scaler.pkl").open("rb") as file:
        scaler = pickle.load(file)
    if (model.input_shape[1:] != (STEPS, 2) or model.output_shape[1:] != (2,)
            or scaler.n_features_in_ != 2):
        raise ValueError("Expected 10 input positions, 2 outputs and a two-column scaler.")
    return model, scaler


def predict_next(model, scaler, points):
    # Scale x and y exactly as in training. Never fit the scaler here.
    scaled = scaler.transform(points)                  # (10, 2)
    batch = scaled.reshape(1, STEPS, 2)               # (1, 10, 2)
    output = model(batch, training=False)              # (1, 2)
    return scaler.inverse_transform(np.asarray(output))[0]


def linear_path(x=2.0, y=3.0, dx=1.2, dy=0.7):
    t = np.arange(STEPS + 1)
    return pd.DataFrame({"x": x + t * dx, "y": y + t * dy}).round(6)


def read_csv(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.lower()
    if df.columns.duplicated().any() or not {"x", "y"}.issubset(df.columns):
        raise ValueError("Include one x column and one y column in the CSV.")
    if "trajectory_id" in df:
        if df["trajectory_id"].isna().any():
            raise ValueError("Fill in every trajectory_id before uploading.")
        selected = st.selectbox("Trajectory ID", df["trajectory_id"].unique())
        df = df.loc[df["trajectory_id"] == selected].copy()
    if len(df) not in (STEPS, STEPS + 1):
        raise ValueError("Use 10 or 11 rows per trajectory. For multiple paths, include trajectory_id.")
    if "time" in df:
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        df = df.sort_values("time")
        times = df["time"].to_numpy(dtype=float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Each time value must be numeric and unique within the selected path.")
        if not np.allclose(np.diff(times), times[1] - times[0]):
            raise ValueError("Choose positions recorded at equal time intervals.")
    return df[["x", "y"]].reset_index(drop=True)


def get_input():
    st.subheader("Input trajectory", anchor=False)
    mode = st.segmented_control("Choose an input method", ["Example", "Manual", "CSV"],
                                default="Example", required=True, label_visibility="collapsed", width="stretch")
    if mode == "Manual":
        st.caption("Enter 10 positions from earliest to latest. Press Enter to apply each edit.")
        base = linear_path().iloc[:STEPS].copy()
        base.index = pd.RangeIndex(1, STEPS + 1, name="Point")
        return st.data_editor(base, key="positions", width="stretch",
                              column_config={"x": "X", "y": "Y"})
    if mode == "CSV":
        st.caption("Use x and y in time order. You can also include trajectory_id and time.")
        example = linear_path()
        example.insert(0, "time", example.index)
        example.insert(0, "trajectory_id", 0)
        st.download_button("Download CSV template", example.to_csv(index=False),
                           "template.csv", "text/csv", icon=":material/download:")
        file = st.file_uploader("Choose a trajectory CSV", type=["csv"])
        if file is None:
            return None
        return read_csv(file)

    st.caption("Set a starting point and the change in position per time step.")
    left, right = st.columns(2)
    x = left.number_input("Start X", 0.0, 10.0, 2.0, 0.5)
    y = right.number_input("Start Y", 0.0, 10.0, 3.0, 0.5)
    dx = st.slider("X per step", -2.0, 2.0, 1.2, 0.1)
    dy = st.slider("Y per step", -2.0, 2.0, 0.7, 0.1)
    return linear_path(x, y, dx, dy)


def plot_path(points, predicted, actual):
    fig = go.Figure()
    fig.add_scatter(
        x=points[:, 0], y=points[:, 1], name="Observed", mode="lines+markers",
        line=dict(color="#08796E", width=3), marker=dict(size=10, line_color="white", line_width=1.5),
        customdata=list(range(1, STEPS + 1)),
        hovertemplate="Point %{customdata}<br>X %{x:.3f} · Y %{y:.3f}<extra></extra>")
    end = np.vstack([points[-1], predicted])
    fig.add_scatter(x=end[:, 0], y=end[:, 1], mode="lines", showlegend=False,
                    line=dict(color="#E06824", dash="dash", width=2.5), hoverinfo="skip")
    fig.add_scatter(x=[predicted[0]], y=[predicted[1]], mode="markers", name="Predicted",
                    marker=dict(size=13, symbol="diamond", color="#E06824"),
                    hovertemplate="Predicted<br>X %{x:.3f} · Y %{y:.3f}<extra></extra>")
    if actual is not None:
        fig.add_scatter(x=[actual[0]], y=[actual[1]], mode="markers", name="Actual",
                        marker=dict(size=18, symbol="circle-open", color="#7054BE", line_width=2.5),
                        hovertemplate="Actual<br>X %{x:.3f} · Y %{y:.3f}<extra></extra>")
    fig.update_layout(
        height=365, margin=dict(l=10, r=16, t=8, b=8),
        plot_bgcolor="#FBFCFD", paper_bgcolor="white", font_color="#365165",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.15, yanchor="top"),
        xaxis_title="X coordinate", yaxis_title="Y coordinate",
        yaxis=dict(scaleanchor="x", scaleratio=1), hovermode="closest")
    fig.update_xaxes(gridcolor="#E2EAF0", zerolinecolor="#ACBCC9", automargin=True)
    fig.update_yaxes(gridcolor="#E2EAF0", zerolinecolor="#ACBCC9", automargin=True)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False})


def main():
    st.html("""
    <style>
    .stMainBlockContainer {max-width: 1180px; padding-top: 3.8rem; padding-bottom: 2rem;}
    .st-key-input_panel, .st-key-forecast {background: light-dark(white, #18212D);}
    .st-key-forecast [data-testid="stMetricValue"] {font-weight: 650;}
    </style>
    """)
    st.title("Trajectory predictor", anchor=False)
    st.write("Enter 10 consecutive positions. The LSTM predicts the next X and Y coordinates automatically.")
    inputs, results = st.columns([1, 1.85], gap="medium")
    with inputs.container(border=True, key="input_panel"):
        try:
            df = get_input()
            if df is not None:
                values = df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("Fill every X and Y cell with a finite number.")
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(str(exc))
            st.stop()
        if df is not None and len(df) == STEPS + 1:
            with st.expander("View 10 input points"):
                st.dataframe(df.iloc[:STEPS].set_axis(range(1, STEPS + 1)), width="stretch")

    with results.container(border=True, key="forecast"):
        st.subheader("Prediction for point 11", anchor=False)
        if df is None:
            st.info("Upload 10 positions. Include an optional 11th position to measure the error.")
            st.stop()
        # The optional 11th row is for evaluation only.
        points = values[:STEPS]
        actual = values[STEPS] if len(values) == STEPS + 1 else None
        try:
            model, scaler = load_assets()
        except (OSError, ValueError, pickle.UnpicklingError, EOFError, TypeError) as exc:
            st.error("Check that your .h5 model and scaler.pkl are beside app.py.")
            st.code(str(exc))
            st.stop()
        if np.any(points < scaler.data_min_) or np.any(points > scaler.data_max_):
            st.warning("Some coordinates are outside the training range. This prediction may be less reliable.")
        predicted = predict_next(model, scaler, points)
        if not np.isfinite(predicted).all():
            st.error("The model returned an invalid coordinate. Check your inputs.")
            st.stop()
        metrics = st.columns(3 if actual is not None else 2)
        metrics[0].metric("Predicted X", f"{predicted[0]:.3f}")
        metrics[1].metric("Predicted Y", f"{predicted[1]:.3f}")
        if actual is not None:
            error = np.linalg.norm(predicted - actual)
            metrics[2].metric("Distance error", f"{error:.3f}",
                              help="Straight-line distance between predicted and actual point 11.")
        plot_path(points, predicted, actual)
        if actual is not None:
            st.caption(f"Actual point 11 is ({actual[0]:.3f}, {actual[1]:.3f}). "
                       "Only the first 10 positions went into the model.")
        else:
            st.caption("The dashed line connects the last input to the predicted position.")


if __name__ == "__main__":
    main()
