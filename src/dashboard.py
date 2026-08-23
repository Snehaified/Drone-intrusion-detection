"""
Stage 5: Dashboard
Minimal Streamlit app to browse pipeline output: annotated video +
risk-level timeline + zone map. Run once pipeline.py has produced output.

Run:
    streamlit run dashboard.py
"""

import json
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Drone Intrusion Detection Dashboard", layout="wide")
st.title("🛸 Unauthorized Drone Intrusion Detection")

log_path = st.sidebar.text_input("Risk log path", "../outputs/risk_log.jsonl")
video_path = st.sidebar.text_input("Annotated video path", "../outputs/pipeline_output_h264.mp4")

try:
    entries = [json.loads(line) for line in open(log_path)]
    df = pd.DataFrame(entries)
except FileNotFoundError:
    st.warning("Run pipeline.py first to generate a risk log.")
    st.stop()

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Annotated feed")
    try:
        st.video(video_path)
    except Exception:
        st.info("Video not found at given path.")

with col2:
    st.subheader("Risk summary")
    risk_counts = df["risk_level"].value_counts()
    st.bar_chart(risk_counts)

    high_risk = df[df["risk_level"] == "red"]
    st.metric("High-risk (red) events", len(high_risk))
    st.metric("Unique tracks", df["track_id"].nunique())

st.subheader("Risk timeline")
timeline = df.pivot_table(index="frame", columns="track_id", values="risk_level", aggfunc="first")
st.dataframe(timeline.fillna(""), use_container_width=True)

st.subheader("Raw event log")
st.dataframe(df, use_container_width=True)
