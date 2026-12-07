"""Streamlit frontend for the AI Data Analyst Agent."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from agent import MODEL_ID, run_analysis
from data_loader import load_csv, load_default_dataset

load_dotenv()

st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide",
)

st.title("📊 AI Data Analyst Agent")
st.caption(
    "Ask questions about your CSV in natural language. The single CrewAI agent "
    "uses predefined Python tools to calculate results from your active dataset."
)

EXAMPLE_QUESTIONS = [
    "What is the total sales revenue?",
    "Which product generates the highest revenue?",
    "Which city has the highest sales?",
    "Show monthly revenue trends.",
    "What is the average transaction value?",
    "Compare sales across product categories.",
    "Which sales channel performs best?",
    "Identify data-quality issues.",
    "Show the top five products by revenue.",
    "Provide three business recommendations based on the dataset.",
]

with st.sidebar:
    st.header("Dataset & Configuration")
    st.write("Choose the bundled practice dataset or upload your own CSV.")
    dataset_choice = st.radio(
        "Dataset source",
        ["Default sales_data.csv", "Upload a CSV"],
        index=0,
    )
    uploaded_file = None
    if dataset_choice == "Upload a CSV":
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    st.divider()
    api_ready = bool(os.getenv("GROQ_API_KEY"))
    try:
        api_ready = api_ready or bool(st.secrets.get("GROQ_API_KEY"))
    except Exception:
        pass
    st.write("**Groq API:** " + ("Configured" if api_ready else "Not configured"))
    st.caption(f"Model: `{MODEL_ID}`")
    st.caption("Python 3.11 · CrewAI · Pandas · Plotly")

try:
    if dataset_choice == "Upload a CSV":
        if uploaded_file is None:
            st.info("Upload a CSV file in the sidebar to begin.")
            st.stop()
        uploaded_file.seek(0)
        df = load_csv(uploaded_file)
        active_name = uploaded_file.name
    else:
        df = load_default_dataset()
        active_name = "sales_data.csv"
except Exception as exc:
    st.error(f"Dataset loading error: {exc}")
    st.stop()

with st.sidebar:
    st.success(f"Loaded: {active_name}")
    st.metric("Records", f"{len(df):,}")
    st.metric("Columns", f"{len(df.columns):,}")

tab_overview, tab_analyze, tab_history = st.tabs(
    ["Dataset Overview", "Ask the Agent", "Session History"]
)

with tab_overview:
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True)
    left, middle, right = st.columns(3)
    left.metric("Rows", f"{df.shape[0]:,}")
    middle.metric("Columns", f"{df.shape[1]:,}")
    right.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    st.subheader("Column information")
    profile = pd.DataFrame({
        "Column": [str(c) for c in df.columns],
        "Data type": [str(t) for t in df.dtypes],
        "Missing values": [int(v) for v in df.isna().sum().values],
        "Missing %": [
            round(float(v) / len(df) * 100, 2) for v in df.isna().sum().values
        ],
    })
    st.dataframe(profile, use_container_width=True)
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        st.subheader("Numerical summary")
        st.dataframe(numeric.describe().T, use_container_width=True)

with tab_analyze:
    st.subheader("Ask a question about your data")
    selected_example = st.selectbox(
        "Example questions",
        ["Choose an example..."] + EXAMPLE_QUESTIONS,
    )
    default_question = "" if selected_example == "Choose an example..." else selected_example
    question = st.text_area(
        "Your question",
        value=default_question,
        placeholder="For example: Which product generated the highest revenue?",
        height=100,
    )
    analyze_clicked = st.button(
        "Analyze with AI Agent",
        type="primary",
        use_container_width=True,
        disabled=not bool(question.strip()),
    )

    if analyze_clicked:
        if not api_ready:
            st.error(
                "GROQ_API_KEY is not configured. Add it to your local .env file "
                "or Streamlit Cloud app secrets."
            )
        else:
            with st.spinner("The AI Data Analyst is inspecting and analyzing your data..."):
                try:
                    answer, artifacts = run_analysis(question, df)
                    st.session_state.setdefault("analysis_history", [])
                    st.session_state["analysis_history"].insert(0, {
                        "question": question,
                        "answer": answer,
                        "tool_calls": artifacts["tool_calls"],
                        "charts": artifacts["charts"],
                        "dataset": active_name,
                    })
                    st.session_state["latest_analysis"] = st.session_state[
                        "analysis_history"
                    ][0]
                except Exception as exc:
                    st.error(
                        "Analysis could not be completed. Check your Groq API key, "
                        "model access and network connection.\n\n"
                        f"Technical detail: {exc}"
                    )

    latest = st.session_state.get("latest_analysis")
    if latest:
        st.divider()
        st.subheader("Agent response")
        st.markdown(latest["answer"])
        with st.expander("Analysis tools used"):
            st.write(latest["tool_calls"])
        if latest["charts"]:
            st.subheader("Visualizations")
            for chart in latest["charts"]:
                if chart["type"] == "line":
                    fig = px.line(
                        x=chart["x"], y=chart["y"], markers=True,
                        title=chart["title"],
                        labels={"x": chart.get("x_label", "X"),
                                "y": chart.get("y_label", "Y")},
                    )
                elif chart["type"] == "histogram":
                    fig = px.histogram(
                        x=chart["x"], title=chart["title"],
                        labels={"x": chart.get("x_label", "Value")},
                    )
                else:
                    fig = px.bar(
                        x=chart["x"], y=chart["y"], title=chart["title"],
                        labels={"x": chart.get("x_label", "Category"),
                                "y": chart.get("y_label", "Value")},
                    )
                st.plotly_chart(fig, use_container_width=True)

with tab_history:
    st.subheader("Current session")
    history = st.session_state.get("analysis_history", [])
    if not history:
        st.info("Your questions and results will appear here during this session.")
    else:
        for index, item in enumerate(history, start=1):
            with st.expander(f"{index}. {item['question']}"):
                st.caption(f"Dataset: {item['dataset']}")
                st.markdown(item["answer"])
                st.caption("Tools: " + ", ".join(item["tool_calls"]))
