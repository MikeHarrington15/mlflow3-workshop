"""
Configuration module - loads environment and sets up MLflow.
"""

import os
from dotenv import load_dotenv
import mlflow

# Load environment variables (searches parent directories)
from pathlib import Path

# Find .env file - check current dir and parent dirs
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

# Databricks/MLflow configuration
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN")
MLFLOW_EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME")  # Preferred over ID

# Unity Catalog location (format: catalog.schema)
UC_LOCATION = os.getenv("PROMPT_REGISTRY_LOCATION", "main.default")

# LLM Configuration
DEFAULT_LLM_ENDPOINT = "databricks-claude-3-7-sonnet"
DEFAULT_TEMPERATURE = 0.7


def get_uc_location() -> str:
    """Get the Unity Catalog location (catalog.schema) from environment."""
    return UC_LOCATION


def get_dataset_name(name: str) -> str:
    """
    Build a fully qualified dataset name using the UC location.
    
    Args:
        name: Short dataset name (e.g., "market_evaluations")
        
    Returns:
        Full UC path (e.g., "catalog.schema.market_evaluations")
    """
    return f"{UC_LOCATION}.{name}"


def get_model_name(name: str) -> str:
    """
    Build a fully qualified model name using the UC location.
    
    Args:
        name: Short model name (e.g., "investment_analyst_v1")
        
    Returns:
        Full UC path (e.g., "catalog.schema.investment_analyst_v1")
    """
    return f"{UC_LOCATION}.{name}"


def setup_mlflow(enable_autolog: bool = True):
    """
    Initialize MLflow with Databricks tracking.
    
    Uses EXPERIMENT_NAME from .env (preferred) or falls back to MLFLOW_EXPERIMENT_ID.
    Creates the experiment if it doesn't exist.
    
    Args:
        enable_autolog: Whether to enable LangChain autologging
        
    Returns:
        The experiment object
    """
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "databricks"))
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc"))
    
    if enable_autolog:
        mlflow.langchain.autolog()
    
    # Prefer EXPERIMENT_NAME, fall back to EXPERIMENT_ID
    if EXPERIMENT_NAME:
        # set_experiment creates if it doesn't exist
        experiment = mlflow.set_experiment(experiment_name=EXPERIMENT_NAME)
    elif MLFLOW_EXPERIMENT_ID:
        experiment = mlflow.get_experiment(MLFLOW_EXPERIMENT_ID)
        mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
    else:
        raise ValueError("Either EXPERIMENT_NAME or MLFLOW_EXPERIMENT_ID must be set in .env")
    
    # Set prompt registry location tag for Unity Catalog
    prompt_location = os.getenv("PROMPT_REGISTRY_LOCATION")
    if prompt_location:
        mlflow.set_experiment_tags({
            "mlflow.promptRegistryLocation": prompt_location
        })
    
    print(f"✓ MLflow {mlflow.__version__} configured")
    print(f"✓ Experiment: {experiment.name}")
    print(f"✓ Experiment ID: {experiment.experiment_id}")
    print(f"✓ Host: {DATABRICKS_HOST}")
    if prompt_location:
        print(f"✓ Prompt Registry: {prompt_location}")
    
    return experiment


def get_llm(endpoint: str = None, temperature: float = None):
    """
    Get a configured ChatDatabricks LLM instance.
    
    Args:
        endpoint: Databricks model serving endpoint
        temperature: Sampling temperature
        
    Returns:
        ChatDatabricks instance
    """
    from databricks_langchain import ChatDatabricks
    
    return ChatDatabricks(
        endpoint=endpoint or DEFAULT_LLM_ENDPOINT,
        temperature=temperature or DEFAULT_TEMPERATURE,
    )
