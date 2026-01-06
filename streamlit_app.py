from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


MU = 3.986004418e14  
EARTH_RADIUS = 6378.137  # km


def prepare_df(df: pd.DataFrame, max_points: Optional[int] = 1500) -> pd.DataFrame:
    """Ensure required columns exist, compute altitude if missing, and optionally downsample for speed."""
    required = ["OBJECT_ID", "INCLINATION", "RA_OF_ASC_NODE", "MEAN_MOTION", "altitude"]

    missing = [c for c in ["OBJECT_ID", "INCLINATION", "RA_OF_ASC_NODE", "MEAN_MOTION"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in debris data: {missing}")

    df = df.copy()
    df = df[[c for c in df.columns if c in required or c in ["MEAN_MOTION"]]]
    df = df.dropna(subset=["OBJECT_ID", "INCLINATION", "RA_OF_ASC_NODE", "MEAN_MOTION"])
    df = df[df["MEAN_MOTION"] > 0]

    if "altitude" not in df.columns:
        mean_motion_rad_s = df["MEAN_MOTION"] * (2 * np.pi / 86400)
        semi_major_axis = (MU / mean_motion_rad_s**2) ** (1 / 3) / 1000
        df["altitude"] = semi_major_axis - EARTH_RADIUS

    if max_points is not None and len(df) > max_points:
        df = df.sample(n=max_points, random_state=42).reset_index(drop=True)
        st.info(f"Downsampled to {max_points} rows for quicker plotting.")

    df["idx"] = df.index
    return df


def load_data(
    raw_path: Path = Path("debris_data.csv"),
    processed_path: Path = Path("streamlit_data.csv"),
    routes_path: Path = Path("streamlit_routes.json"),
    max_points: int = 1500,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    #Load debris data and routes, preferring real debris_data.csv over synthetic.

    df_source = "synthetic"
    has_routes = routes_path.exists()
    if raw_path.exists():
        df = pd.read_csv(raw_path)
        df_source = "raw"
    elif processed_path.exists():
        df = pd.read_csv(processed_path)
        df_source = "processed"
    else:
        st.warning("No debris_data.csv or streamlit_data.csv found; generating synthetic sample.")
        df = pd.DataFrame(
            {
                "OBJECT_ID": [f"DEB_{i}" for i in range(500)],
                "INCLINATION": np.random.normal(98.6, 0.5, 500),
                "RA_OF_ASC_NODE": np.random.uniform(0, 360, 500),
                "MEAN_MOTION": np.random.normal(14.1, 0.5, 500),
            }
        )

    df = prepare_df(df, max_points=None if has_routes else max_points)

    if df_source == "raw" and processed_path.exists() and routes_path.exists():
        st.info("Using debris_data.csv; rerun the notebook to regenerate routes if they look misaligned.")

    routes_df = None
    if has_routes:
        routes_df = pd.read_json(routes_path)
    else:
        st.info("streamlit_routes.json not found; routes selector will be empty.")

    return df, routes_df


def to_cartesian(df: pd.DataFrame) -> pd.DataFrame:
    """Convert RAAN/inclination/altitude to x,y,z for visualization."""
    r = EARTH_RADIUS + df["altitude"]
    ra_rad = np.deg2rad(df["RA_OF_ASC_NODE"])
    inc_rad = np.deg2rad(df["INCLINATION"])
    x = r * np.cos(inc_rad) * np.cos(ra_rad)
    y = r * np.cos(inc_rad) * np.sin(ra_rad)
    z = r * np.sin(inc_rad)
    xyz = df.copy()
    xyz[["x", "y", "z"]] = np.vstack([x, y, z]).T
    return xyz


def plot_3d(df_xyz: pd.DataFrame, route: Optional[List[int]], title: str):
    """Plot debris cloud and optional route in 3D."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=df_xyz["x"],
            y=df_xyz["y"],
            z=df_xyz["z"],
            mode="markers",
            marker=dict(
                size=4,
                color=df_xyz["altitude"],
                colorscale="Viridis",
                colorbar=dict(title="Altitude (km)"),
            ),
            text=df_xyz["OBJECT_ID"],
            name="Debris",
        )
    )

    if route:
        ordered = df_xyz.iloc[route]
        fig.add_trace(
            go.Scatter3d(
                x=ordered["x"],
                y=ordered["y"],
                z=ordered["z"],
                mode="lines+markers",
                line=dict(color="red", width=4),
                marker=dict(size=5, color="red"),
                text=ordered["OBJECT_ID"],
                name="Route",
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="x (km)",
            yaxis_title="y (km)",
            zaxis_title="z (km)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def main():
    st.set_page_config(page_title="Debris Routes 3D", layout="wide")
    st.title("Debris Routing 3D Visualizer")
    st.caption("Powered by data from the Jupyter notebook (Greedy / SA / GA).")

    df, routes_df = load_data()

    st.sidebar.header("Data")
    uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.sidebar.success("Using uploaded data.")

    st.sidebar.header("Route selection")
    route_choice = None
    route_label = "No route selected"
    if routes_df is not None and not routes_df.empty:
        algorithms = routes_df["algorithm"].tolist()
        choice = st.sidebar.selectbox("Algorithm", algorithms, index=0)
        route_row = routes_df[routes_df["algorithm"] == choice].iloc[0]
        route_choice = route_row["route"]
        route_label = f"{choice} | cost={route_row['cost']:.0f}, time={route_row['time']:.3f}s"
    else:
        st.sidebar.info("No routes available; showing points only.")

    df_xyz = to_cartesian(df)

    col1, col2 = st.columns([2, 1], gap="large")
    with col1:
        st.subheader("3D Debris Cloud")
        fig = plot_3d(df_xyz, route_choice, route_label)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Data Snapshot")
        st.dataframe(df.head(20))
        if routes_df is not None and not routes_df.empty:
            st.subheader("Routes Summary")
            st.dataframe(routes_df)
        st.markdown(
            "Route order is shown as a red path. Colors on points reflect altitude."
        )


if __name__ == "__main__":
    main()

