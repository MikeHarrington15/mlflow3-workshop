# Databricks-Only Notebooks

This folder contains notebooks that **must be run on Databricks** - they will not work in a local environment.

## Why Databricks-Only?

These features require the Databricks backend infrastructure:

| Feature | Why Databricks-Only |
|---------|---------------------|
| **Permanent Scorers** | `Scorer.register()` persists scorers on Databricks servers |
| **Production Monitoring** | `Scorer.start()` connects to Databricks monitoring infrastructure |
| **Sampling Config** | `ScorerSamplingConfig` is for online evaluation of production traces |

## Notebooks

### `01_permanent_scorers.ipynb`

Demonstrates registered scorers for production monitoring:

- **research_quality_pass_fail** - Checks for key investment analysis components
- **decision_validity_pass_fail** - Validates decision format (LOOK TO INVEST, READ DEEPER, IGNORE)
- **has_justification_pass_fail** - Ensures sufficient explanation length
- **contains_numbers_pass_fail** - Checks for quantitative data
- **decision_alignment_pass_fail** - Validates decision matches sentiment

These scorers become **permanent** on the Databricks server and automatically evaluate new traces.

### `02_auto_scorers.ipynb`

**Production-ready notebook** for populating the MLflow Scorers tab with auto-running evaluations:

- Includes pip install command (uncommented) for MLflow upgrade
- Each scorer in its own cell with detailed documentation
- Scorers start automatically with 100% sampling rate
- Results appear in the MLflow UI → Traces → Scorers tab

**Key Features:**
- Step-by-step setup with version check and Python restart
- Individual cells for each scorer (easy debugging)
- Comprehensive management commands (list, stop, restart, delete)
- Clear confirmation output with scorer summary table

## Local Alternatives

For local development, use the ephemeral scorers in `notebooks/03_evaluation_framework.ipynb`:

```python
from mlflow.genai.scorers import scorer

@scorer
def my_scorer(inputs, outputs, expectations, trace):
    return True  # or False

# Use with evaluate() - not persistent
results = mlflow.genai.evaluate(
    data=dataset,
    predict_fn=my_agent,
    scorers=[my_scorer]
)
```

## Running on Databricks

1. Import this notebook to your Databricks workspace
2. Attach to a cluster with `mlflow[databricks]>=3.1.0`
3. Run all cells to register and start scorers
4. Scorers will persist and evaluate traces automatically
