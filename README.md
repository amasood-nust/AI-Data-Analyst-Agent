# AI Data Analyst Agent

A beginner-friendly, single-agent data-analysis application built with Python 3.11,
CrewAI, Groq (`openai/gpt-oss-20b`), Streamlit, Pandas, NumPy and Plotly.

The user asks questions in natural language. One CrewAI agent selects from six
predefined Python tools and analyzes the active CSV. Numerical calculations are
performed by Pandas/NumPy tools, not invented by the language model.

## Features

- One AI Data Analyst agent and one CrewAI task per question
- Groq API with `openai/gpt-oss-20b`
- Six tools: dataset information, statistics, sales analysis, filtering,
  data quality and visualization
- Bundled `sales_data.csv` plus user-uploaded CSV support
- Dataset preview, schema/missing-value profile and numerical summary
- Plotly charts returned from actual dataset calculations
- Session analysis history
- API keys read from `.env` locally or Streamlit secrets in the cloud
- No arbitrary LLM-generated Python execution; no automatic data cleaning

## Project structure

```text
ai-data-analyst-agent/
├── app.py
├── agent.py
├── tools.py
├── data_loader.py
├── requirements.txt
├── sales_data.csv
├── .env.example
├── .gitignore
└── README.md
```

## 1. Requirements

- Python 3.11
- A Groq API key
- Git and a GitHub account for deployment

## 2. Run locally

Open a terminal in this project folder.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your real Groq API key.
Never commit `.env` to GitHub.

Run the application:

```bash
streamlit run app.py
```

Streamlit prints a local URL (normally http://localhost:8501).

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`, then run:

```powershell
streamlit run app.py
```

## 3. Groq API configuration

The project uses the CrewAI LiteLLM provider route:

```python
LLM(
    model="groq/openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
)
```

The `groq/` prefix selects the Groq provider in LiteLLM. The model identifier
after the prefix is the exact Groq model ID: `openai/gpt-oss-20b`.

For Streamlit Community Cloud, open the deployed app's **Settings → Secrets**
and add:

```toml
GROQ_API_KEY = "paste-your-real-groq-api-key-here"
```

Do not add the key to `app.py`, `agent.py`, GitHub, or README.

## 4. GitHub repository setup

Create a new empty GitHub repository, for example `ai-data-analyst-agent`.

From the project directory:

```bash
git init
git add app.py agent.py tools.py data_loader.py requirements.txt sales_data.csv .env.example .gitignore README.md
git commit -m "Initial AI Data Analyst Agent"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ai-data-analyst-agent.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. Confirm that `.env` is not
listed in the files being committed.

## 5. Deploy on Streamlit Community Cloud

1. Push the project to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Select **Create app** and choose your repository and `main` branch.
4. Set the main file path to `app.py`.
5. Deploy the app.
6. Open the app's settings and add the `GROQ_API_KEY` secret shown above.
7. Restart/redeploy the app and test the sample questions.

The default CSV is loaded using a path relative to the project module, so the app
does not depend on a local absolute path.

## 6. Suggested test plan

Run each question against the bundled dataset and verify the result is traceable
to the tool output:

1. What is the total revenue?
2. Which product has the highest revenue?
3. Which city generates the highest revenue?
4. What is the monthly revenue trend?
5. What is the average quantity sold per transaction?
6. Which category contributes the most revenue?
7. How many missing values are present?
8. Are there duplicate transactions?
9. Which sales channel generates the highest revenue?
10. Provide three business recommendations based on the dataset.

Also upload a second CSV and verify that the same tools analyze the newly active
dataset rather than the default file.

## 7. How the modules connect

- `app.py` loads the chosen CSV, displays its preview, accepts the question and
  calls `run_analysis()`. It renders returned charts with Plotly.
- `agent.py` creates one CrewAI agent, one task and one sequential crew for each
  question. It passes the active DataFrame into the tool factory.
- `tools.py` creates six tool functions bound to a copy of the active DataFrame.
  Each tool performs a specific, predefined analysis and returns actual results.
- `data_loader.py` loads CSV data, handles common encoding issues and creates a
  compact dataset profile.

## 8. Important notes and limitations

- The supplied practice dataset has 1,001 data rows and 12 business columns.
  It includes one duplicate full row, missing values in `City` and
  `Discount_Percent`, and 2026 transactions.
- The original CSV is not overwritten or cleaned. The tools report quality
  issues without modifying source records.
- The filtering tool supports exact equality filters using exact column names.
  Example: `{"City":"Lahore","Category":"Electronics"}`.
- For uploaded CSV files, generic dataset and numerical analysis works with
  arbitrary columns. Sales-specific results and charts require recognizable
  revenue, date, quantity and category-like columns.
- A tool call is required for every completed agent response. If the agent
  returns without calling a tool, the app reports that instead of presenting
  an unsupported answer.
- Package version ranges are bounded to major versions for compatibility.
  Always test a fresh installation before a production deployment because
  CrewAI, Streamlit and provider SDKs evolve.
