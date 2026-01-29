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

# LLM Configuration
DEFAULT_LLM_ENDPOINT = "databricks-claude-3-7-sonnet"
DEFAULT_TEMPERATURE = 0.7


def setup_mlflow(enable_autolog: bool = True) -> str:
    """
    Initialize MLflow with Databricks tracking.
    
    Args:
        enable_autolog: Whether to enable LangChain autologging
        
    Returns:
        The experiment ID
    """
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "databricks"))
    mlflow.set_registry_uri(os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc"))
    
    if enable_autolog:
        mlflow.langchain.autolog()
    
    experiment = mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
    
    # Set prompt registry location tag for Unity Catalog
    prompt_location = os.getenv("PROMPT_REGISTRY_LOCATION")
    if prompt_location:
        mlflow.set_experiment_tags({
            "mlflow.promptRegistryLocation": prompt_location
        })
    
    print(f"✓ MLflow {mlflow.__version__} configured")
    print(f"✓ Experiment: {experiment.name}")
    print(f"✓ Host: {DATABRICKS_HOST}")
    if prompt_location:
        print(f"✓ Prompt Registry: {prompt_location}")
    
    return MLFLOW_EXPERIMENT_ID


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
