# MLflow 3 Investment Analysis Demo

**Author:** Michael Harrington

A comprehensive walkthrough demonstrating MLflow 3+ capabilities for GenAI/LLM application development, from tracing and prompt versioning to evaluation and production monitoring. Uses a realistic investment analysis pipeline built with LangGraph.

## Why MLflow 3?

[Product Overview Video]()

MLflow 3 introduces first-class support for GenAI applications, addressing the unique challenges of LLM-based systems:

| Challenge | MLflow 3 Solution |
|-----------|-------------------|
| **Debugging LLM chains** | Full tracing with input/output visibility at every step |
| **Prompt management** | Versioned prompts in Unity Catalog with aliases |
| **Model serialization** | "Models from Code" - no pickle issues with LLMs |
| **LLM evaluation** | Custom scorers for domain-specific quality metrics |
| **Human feedback** | Labeling sessions for expert review |
| **Production monitoring** | Registered scorers that evaluate live traces |

---

## Project Structure

```
MLFlow3/
├── README.md                          # This walkthrough
├── requirements.txt                   # Python dependencies (MLflow 3.8+)
├── .env                               # Databricks credentials (git-ignored)
│
├── notebooks/                         # Step-by-step tutorials (run locally)
│   ├── 00_setup_and_environment.ipynb # Environment setup & connection test
│   ├── 01_tracing_basics.ipynb        # Basic MLflow tracing with LangGraph
│   ├── 02_langgraph_integration.ipynb # Multi-node pipeline with decisions
│   ├── 02b_model_versioning.ipynb     # Log models using "Models from Code"
│   ├── 02c_web_search_agent.ipynb     # Optional: live You.com search in the agent
│   ├── 03_evaluation_framework.ipynb  # LLM evaluation with custom scorers
│   ├── 04_labeling_and_feedback.ipynb # Human labeling & programmatic feedback
│   └── (model .py files created by 02b/02c)  # investment_analyst.py, live_search_*.py
│
├── src/                               # Shared Python modules
│   ├── __init__.py
│   ├── config.py                      # MLflow setup, LLM configuration
│   ├── prompts.py                     # Prompt registry with versioning
│   └── agent.py                       # Reusable investment agent
│
└── databricks/                        # Databricks-only notebooks
    ├── README.md                      # Explains Databricks-only features
    └── 01_permanent_scorers.ipynb     # Registered scorers for production
```

---

## Quick Start

### 1. Environment Setup

**Requires Python 3.12** (3.13+ not yet supported by ML packages)

```bash
# Install Python 3.12 if needed
brew install python@3.12        # macOS
# Windows: download from python.org/downloads

# Create and activate virtual environment
python3.12 -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Credentials

Copy the example environment file and fill in your values:

```bash
cp .env.example .env   # macOS/Linux
copy .env.example .env # Windows
```

Edit `.env` with your credentials. Required variables:

```bash
# Databricks Configuration
# Find these values: Experiments tab → Create New → "Develop Locally"

# Your Databricks workspace URL
DATABRICKS_HOST=https://your-workspace.cloud.databricks.com

# Personal Access Token (User Settings → Developer → Access Tokens)
DATABRICKS_TOKEN=dapi...your-token...

# MLflow tracking configuration
MLFLOW_TRACKING_URI=databricks
MLFLOW_REGISTRY_URI=databricks-uc

# Experiment ID (from the Experiments tab URL or "Develop Locally" dialog)
MLFLOW_EXPERIMENT_ID=123456789

# Unity Catalog location for prompts and models (format: catalog.schema)
PROMPT_REGISTRY_LOCATION=your_catalog.your_schema

# Experiment name (optional - used if MLFLOW_EXPERIMENT_ID is not set)
EXPERIMENT_NAME=/Users/your-email@example.com/your-experiment-name
```

**Optional** (for notebook 02c – Web Search Agent):

```bash
# You.com API key – only needed to run live web search in 02c_web_search_agent.ipynb
# Get a key at https://api.you.com/ ; if unset, 02c still runs but research has no live search results
# YOU_API_KEY=your-api-key
```

**To find these values:**
1. Go to the **Experiments** tab in Databricks
2. Create a new experiment (or open an existing one)
3. Click **"Develop Locally"** to see your credentials

### 3. Run Notebooks

Open notebooks in order: **00 → 01 → 02 → 02b → 02c (optional) → 03 → 04**. Use the "MLflow3 (venv)" kernel. Notebook **02c** is optional and requires `YOU_API_KEY` in `.env` for live web search.

---

## Notebook Walkthrough

### 00 - Setup and Environment
**File:** `notebooks/00_setup_and_environment.ipynb`

**Purpose:** Verify your environment is correctly configured before running other notebooks.

**What it demonstrates:**
- Loading credentials from `.env` file using `python-dotenv`
- Connecting to Databricks MLflow tracking server
- Verifying experiment access and artifact locations

**Key takeaway:** Always verify connectivity before diving into complex workflows. This notebook confirms MLflow can reach your Databricks workspace.

---

### 01 - Tracing Basics
**File:** `notebooks/01_tracing_basics.ipynb`

**Purpose:** Introduce MLflow's tracing capabilities with a simple LangGraph agent.

**What it demonstrates:**
- **Autologging**: `mlflow.langchain.autolog()` automatically captures all LangChain/LangGraph operations
- **`@mlflow.trace` decorator**: Wrap any function to create a traced span
- **Single-node LangGraph**: Simplest possible graph structure

**Architecture:**
```
[START] → [Investment Analyzer] → [END]
              │
              ▼
         LLM generates
         analysis text
```

**Key takeaway:** With just 2 lines (`setup_mlflow()` and `@mlflow.trace`), you get full visibility into LLM calls, including prompts, responses, token counts, and latency.

---

### 02 - LangGraph Multi-Node Integration
**File:** `notebooks/02_langgraph_integration.ipynb`

**Purpose:** Build a realistic multi-step pipeline where one LLM's output feeds into another.

**What it demonstrates:**
- **Multi-node pipelines**: Chain multiple LLM calls with specialized prompts
- **Structured state**: `TypedDict` to pass data between nodes
- **Decision outputs**: Generate actionable recommendations (LOOK TO INVEST / READ DEEPER / IGNORE)
- **Prompt registration**: Store prompts in MLflow's Prompt Registry for versioning

**Architecture:**
```
[START] → [Research Analyst] → [Investment Decision] → [END]
                 │                        │
                 ▼                        ▼
         Detailed analysis       LOOK TO INVEST
         of the investment       READ DEEPER
                                 IGNORE
```

**Key takeaway:** Complex LLM workflows need tracing. MLflow shows exactly how data flows between nodes, making it easy to debug why a decision was made.

---

### 02b - Model Versioning
**File:** `notebooks/02b_model_versioning.ipynb`

**Purpose:** Log the LangGraph pipeline as a versioned MLflow model using "Models from Code."

**What it demonstrates:**
- **Models from Code**: Save models as Python files instead of pickled objects
- **`mlflow.langchain.log_model()`**: Log LangGraph pipelines with dependencies
- **Model loading**: Load and invoke models from MLflow

**Why "Models from Code"?**
Traditional pickling fails with LLMs because:
- LLM clients have network connections that can't serialize
- LangGraph components have complex internal state
- Debugging pickled objects is nearly impossible

Models from Code solves this by saving a Python file that recreates the model:

```python
# Model file (investment_analyst.py)
pipeline = create_pipeline()
set_model(pipeline)  # MLflow loads this
```

**Key takeaway:** Use `lc_model="path/to/model.py"` to log LangGraph models. This creates reproducible, debuggable model artifacts.

---

### 02c - Web Search Agent (You.com API)
**File:** `notebooks/02c_web_search_agent.ipynb`

**Purpose:** Add live web search to the investment analyst using the You.com API. Optional; builds on 02 and 02b.

**What it demonstrates:**
- **Prompt versioning with aliases**: Register a second version of `research_analyst` optimized for search results, with alias **`youSearch`** (02/02b keep using `@latest`)
- **Models from Code with retrieval**: Create **`live_search_investment_analyst`** — pipeline `START → search (You.com API) → research (LLM) → decision → END`
- **Graceful fallback**: If `YOU_API_KEY` is not set in `.env`, the notebook and agent still run; research simply has no live search results
- **Traced invocations**: Run the model to produce traces for observability

**Architecture:**
```
[START] → [Search - You.com API] → [Research - LLM, youSearch prompt] → [Decision] → [END]
```

**Key takeaway:** Separate retrieval (search node) from synthesis (research node) for clear tracing. Use prompt aliases when one codebase needs different prompt versions (e.g. with vs without search).

---

### 03 - Evaluation Framework
**File:** `notebooks/03_evaluation_framework.ipynb`

**Purpose:** Create evaluation datasets and run systematic LLM evaluation with custom scorers.

**What it demonstrates:**
- **Evaluation datasets**: Store test cases with inputs and expected outputs
- **Custom scorers**: Domain-specific metrics using `@scorer` decorator
- **`mlflow.genai.evaluate()`**: Run evaluation across multiple test cases
- **Results tracking**: View pass rates and detailed results

**Scorers defined:**
| Scorer | What it checks |
|--------|----------------|
| `decision_matches_expected` | Does output match expected decision? |
| `has_reasoning` | Is there sufficient explanation (50+ chars)? |
| `has_analysis` | Is research analysis present (100+ chars)? |
| `mentions_expected_facts` | Are expected facts mentioned? (0.0-1.0 score) |
| `risk_acknowledged` | Does output acknowledge risk level? |

**Key takeaway:** LLM evaluation requires domain-specific metrics. Generic metrics like BLEU don't capture investment analysis quality. Custom scorers let you encode expert judgment.

---

### 04 - Labeling and Feedback
**File:** `notebooks/04_labeling_and_feedback.ipynb`

**Purpose:** Enable human-in-the-loop evaluation through labeling sessions and programmatic feedback.

**What it demonstrates:**
- **Label schemas**: Define structured feedback formats (categorical, text, expected facts)
- **Labeling sessions**: Create review workflows for domain experts
- **Adding traces**: Queue traces for human review
- **Programmatic feedback**: Add automated assessments to traces
- **Querying traces**: Search and filter traces in the experiment

**Two types of feedback:**
1. **Human labels**: Experts review traces in Databricks Review App
2. **Programmatic assessments**: Code-based checks logged automatically

**Key takeaway:** Production LLM systems need continuous feedback loops. Labeling sessions let experts provide ground truth, while programmatic feedback catches obvious issues automatically.

---

## Source Modules

### src/config.py
**Purpose:** Centralized configuration for MLflow and LLM setup.

**Key functions:**
- `setup_mlflow(enable_autolog=True)`: Initialize MLflow tracking with autologging
- `get_llm(endpoint, temperature)`: Get a configured `ChatDatabricks` instance

**Why centralize?** Avoids repeating configuration across notebooks. Change the LLM endpoint once, and all notebooks use it.

---

### src/prompts.py
**Purpose:** Prompt management with local definitions and MLflow Prompt Registry integration.

**Key features:**
- **Local registry**: `PROMPT_REGISTRY` dict for development
- **MLflow registration**: `register_prompt()` pushes to Unity Catalog
- **Versioned loading**: `load_prompt(name, version)` for production
- **Aliasing**: `set_prompt_alias()` for "production" / "staging" labels

**Prompts included:**
| Name | Purpose |
|------|---------|
| `research_analyst` | Generate detailed investment research |
| `investment_analyst` | Make LOOK TO INVEST / READ DEEPER / IGNORE decisions |

**Key takeaway:** Prompts are code. Version them like code. MLflow Prompt Registry provides Git-like versioning for prompts.

---

### src/agent.py
**Purpose:** Reusable investment analysis agent used across evaluation and labeling notebooks.

**Key features:**
- **Singleton pipeline**: `get_pipeline()` creates once, reuses everywhere
- **`@mlflow.trace` decorated**: All invocations are traced automatically
- **Structured output**: Returns `{response, decision, reasoning, analysis}`

**Why a shared agent?** Evaluation and labeling need to run the same code. A shared module ensures consistency.

---

## Databricks-Only Features

### databricks/01_permanent_scorers.ipynb

**Purpose:** Create **registered scorers** that persist on the Databricks server for production monitoring.

**What it demonstrates:**
- **`scorer.register()`**: Persist scorer on Databricks backend
- **`scorer.start()`**: Begin evaluating production traces
- **`ScorerSamplingConfig`**: Control evaluation rate (100% = every trace)

**Scorers registered:**
| Name | PASS condition |
|------|----------------|
| `research_quality_pass_fail` | 3+ key components (revenue, market, risk, etc.) |
| `decision_validity_pass_fail` | Valid decision format |
| `has_justification_pass_fail` | 20+ words in output |
| `contains_numbers_pass_fail` | Quantitative data present |
| `decision_alignment_pass_fail` | Decision matches sentiment |

**Why Databricks-only?** These features require Databricks infrastructure:
- Scorers persist on the server
- Automatic evaluation of incoming traces
- Centralized monitoring dashboard

**Local alternative:** Use `@scorer` with `mlflow.genai.evaluate()` for ephemeral evaluation (see notebook 03).

---

## MLflow 3 Feature Summary

| Feature | Notebook | MLflow API |
|---------|----------|------------|
| **Tracing** | 01, 02, 02c | `mlflow.langchain.autolog()`, `@mlflow.trace` |
| **Prompt Registry** | 02, 02c | `mlflow.genai.register_prompt()`, `load_prompt()`, `set_prompt_alias()` |
| **Models from Code** | 02b, 02c | `mlflow.langchain.log_model(lc_model="file.py")` |
| **Web search (You.com)** | 02c | Optional `YOU_API_KEY` in `.env` |
| **Evaluation Datasets** | 03 | `create_dataset()`, `dataset.merge_records()` |
| **Custom Scorers** | 03, databricks/01 | `@scorer` decorator |
| **Batch Evaluation** | 03 | `mlflow.genai.evaluate()` |
| **Labeling Sessions** | 04 | `labeling.create_labeling_session()` |
| **Programmatic Feedback** | 04 | `mlflow.log_feedback()` |
| **Production Monitoring** | databricks/01 | `scorer.register()`, `scorer.start()` |

---

## Best Practices

### 1. Always trace in development
Enable autologging early. Traces are invaluable for debugging unexpected LLM behavior.

### 2. Version your prompts
Prompt changes are model changes. Use the Prompt Registry to track what worked.

### 3. Use Models from Code
Avoid pickle serialization issues. Your model file is readable and debuggable.

### 4. Create domain-specific scorers
Generic NLP metrics don't capture business requirements. Encode expert judgment in scorers.

### 5. Combine human and automated feedback
Automated checks catch obvious issues. Human review provides ground truth for edge cases.

### 6. Start with evaluation datasets early
Don't wait until production. Build test cases as you develop.

---

## Troubleshooting

**"DATABRICKS_TOKEN not set"**
→ Ensure `.env` file exists and is in the project root

**"Experiment not found"**
→ Create the experiment in Databricks first, then copy the ID to `.env`

**"Models from Code" import errors**
→ Ensure all dependencies are in `pip_requirements` when logging

**Traces not appearing in UI**
→ Check `MLFLOW_TRACKING_URI=databricks` is set correctly

---

## Next Steps

After completing this walkthrough:

1. **Customize the agent**: Modify prompts in `src/prompts.py` for your use case
2. **Add more scorers**: Create domain-specific evaluation metrics
3. **Deploy to production**: Register the model to Unity Catalog and serve via Model Serving
4. **Enable monitoring**: Run `databricks/01_permanent_scorers.ipynb` to start production scoring

---

## Requirements

- **Python 3.12** (3.13+ not yet supported - ML packages lack pre-built wheels)
- MLflow 3.8.0+
- Databricks workspace with Unity Catalog
- Access to a Databricks model serving endpoint (e.g., `databricks-claude-3-7-sonnet`)
