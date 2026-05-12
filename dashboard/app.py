"""
Streamlit Dashboard — Interactive analytics viewer.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Padel Analytics",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme CSS
st.markdown("""
<style>
    .main { background-color: #0D1117; }
    .stMetric { background-color: #161B22; border-radius: 8px; padding: 10px; }
    h1, h2, h3 { color: #58A6FF; }
</style>
""", unsafe_allow_html=True)

st.title("Padel Game Analytics Dashboard")

#Sidebar
with st.sidebar:
    st.header("Load Data")
    json_file = st.file_uploader("Upload Report JSON", type=["json"])
    csv_file = st.file_uploader("Upload Shots CSV", type=["csv"])

    st.divider()
    st.info("Process a video with main.py first, then upload the outputs here.")

if json_file is None:
    # Show demo mode with placeholder
    st.info("Upload a report JSON to see analytics. Run main.py first.")
    st.stop()

#Load data
report = json.load(json_file)
df = pd.read_csv(csv_file) if csv_file else None

#Summary metrics
summary = report.get("summary", {})
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Shots", summary.get("total_shots", 0))
with col2:
    st.metric("Total Rallies", summary.get("total_rallies", 0))
with col3:
    st.metric("Shots/Minute", summary.get("shots_per_minute", 0))
with col4:
    st.metric("Top Shot", summary.get("most_common_shot", "N/A").title())

st.divider()

#Shot distribution
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Shot Distribution")
    dist = report.get("shot_distribution", {})
    labels = list(dist.keys())
    counts = [dist[k]["count"] for k in labels]

    fig_pie = px.pie(
        names=labels, values=counts,
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("Shot Frequency")
    fig_bar = px.bar(
        x=labels, y=counts,
        color=labels,
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig_bar.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        showlegend=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)

#Timeline
if df is not None:
    st.subheader("Shot Timeline")
    fig_timeline = px.scatter(
        df, x="timestamp_sec", y="shot_type",
        color="player_id", size="confidence",
        hover_data=["frame", "confidence", "ball_x", "ball_y"],
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_timeline.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

#Player stats
st.subheader("Player Statistics")
player_stats = report.get("player_stats", {})

for player_id, stats in player_stats.items():
    with st.expander(f"📊 {player_id}", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Shots", stats["total_shots"])
        c2.metric("Avg Confidence", f"{stats['avg_confidence']:.1%}")
        c3.metric("FH/BH Ratio", stats["forehand_backhand_ratio"])
        c4.metric("Dominant Shot", stats["dominant_shot"].title())

#FH vs BH ratio
fh_bh = report.get("forehand_backhand_ratio", {})
if fh_bh:
    st.subheader("Forehand vs Backhand")
    fig_fhbh = go.Figure(go.Bar(
        x=["Forehand", "Backhand"],
        y=[fh_bh.get("forehand_count", 0), fh_bh.get("backhand_count", 0)],
        marker_color=["#2ECC71", "#E74C3C"]
    ))
    fig_fhbh.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )
    st.plotly_chart(fig_fhbh, use_container_width=True)