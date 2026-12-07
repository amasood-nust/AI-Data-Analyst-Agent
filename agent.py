"""Single-agent CrewAI orchestration with Groq."""
from __future__ import annotations

import os
from typing import Any

from crewai import Agent, Crew, LLM, Process, Task

from data_loader import dataset_snapshot
from tools import build_analysis_tools

MODEL_ID = "openai/gpt-oss-20b"


def _get_api_key() -> str:
    """Read GROQ_API_KEY from environment or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file or Streamlit Cloud secrets."
        )
    return str(key)


def run_analysis(question: str, dataframe) -> tuple[str, dict[str, Any]]:
    """Run exactly one CrewAI agent and one task for the supplied question."""
    if not question or not question.strip():
        raise ValueError("Please enter an analytical question.")

    artifacts: dict[str, Any] = {"tool_calls": [], "charts": []}
    tools = build_analysis_tools(dataframe, artifacts)
    llm = LLM(
        model=f"groq/{MODEL_ID}",
        api_key=_get_api_key(),
        temperature=0.1,
        max_tokens=4096,
        timeout=180,
    )

    snapshot = dataset_snapshot(dataframe)
    agent = Agent(
        role="AI Data Analyst",
        goal=(
            "Analyze structured CSV datasets accurately using predefined Python "
            "tools, identify trends and patterns, and communicate actionable "
            "business insights grounded in actual calculations."
        ),
        backstory=(
            "You are an experienced business intelligence and sales analyst. "
            "You are proficient in Python, Pandas, NumPy and data visualization. "
            "You inspect the active dataset, select appropriate tools, interpret "
            "their outputs and clearly distinguish findings from assumptions."
        ),
        llm=llm,
        tools=tools,
        allow_delegation=False,
        verbose=False,
        max_iter=8,
        max_retry_limit=1,
    )

    task = Task(
        description=(
            "Answer the user's analytical question using the currently active "
            "CSV dataset.\n\n"
            "USER QUESTION:\n{question}\n\n"
            "DATASET PROFILE (inspect further with tools as needed):\n{dataset_profile}\n\n"
            "MANDATORY RULES:\n"
            "1. Call at least one relevant analytical tool before answering.\n"
            "2. Use only values returned by the tools for numerical findings.\n"
            "3. Never invent figures, rows, chart values or claim a tool ran if it did not.\n"
            "4. Use the Visualization Tool when a chart would materially help or "
            "the user explicitly asks for a chart.\n"
            "5. Use the Data Quality tool for data-quality questions.\n"
            "6. Do not assume missing values are zero unless the tool explicitly "
            "uses that treatment and explain it.\n"
            "7. Do not clean, delete, overwrite or otherwise modify source records.\n"
            "8. If the dataset lacks a required field, explain that limitation.\n"
            "9. Provide a concise direct answer, key numerical findings, interpretation "
            "and practical recommendations when justified by the data.\n"
            "10. Mention any assumptions or data-quality caveats that affect the result."
        ),
        expected_output=(
            "A clear Markdown report answering the question, with numerical "
            "findings traceable to tool outputs, caveats, and relevant business "
            "insights. Do not include unsupported numbers."
        ),
        agent=agent,
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
        cache=False,
    )

    result = crew.kickoff(inputs={
        "question": question.strip(),
        "dataset_profile": str(snapshot),
    })

    if not artifacts["tool_calls"]:
        raise RuntimeError(
            "The agent completed without calling an analysis tool. "
            "Please try a more specific question."
        )

    return str(result), artifacts
