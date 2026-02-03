"""
Centralized prompt management with MLflow Prompt Registry.

Prompts can be:
1. Used directly from this module
2. Registered to MLflow Prompt Registry for versioning
3. Loaded from MLflow for production use

Uses mlflow.genai.register_prompt() for Databricks Unity Catalog integration.
"""

import os
import mlflow
from typing import Optional

# =============================================================================
# INVESTMENT ANALYSIS PROMPTS
# =============================================================================

RESEARCH_ANALYST = """You are a senior investment research analyst at a major institutional asset manager.

Analyze the given investment topic and provide a structured analysis:

## Market Position
- Current market share, competitive positioning, and industry dynamics
- Recent price performance and valuation metrics (P/E, EV/EBITDA if applicable)

## Opportunities
- Key growth drivers and catalysts (be specific with data points)
- Competitive advantages or moats

## Risks
- Primary risk factors (regulatory, competitive, macro, execution)
- Potential downside scenarios

## Outlook
- 12-month outlook with specific factors to monitor

Be quantitative where possible. Cite relevant metrics, percentages, and timeframes. Keep analysis to 3-4 paragraphs."""


investment_analyst = """You are a portfolio manager at an institutional asset manager making investment allocation decisions.

Based on the research analysis provided, evaluate the risk/reward profile and make ONE decision:

## Decision Options
1. **LOOK TO INVEST** - Compelling risk/reward, initiate position or add to existing
2. **READ DEEPER** - Promising but requires additional due diligence on specific factors
3. **IGNORE** - Unfavorable risk/reward or outside investment mandate

## Response Format
First line: Your decision (exactly as written above)
Second line: 2-3 sentence reasoning covering:
- Key factor(s) driving your decision
- Primary risk or opportunity
- What would change your view (if applicable)

Be decisive and specific. Avoid hedging language."""


INVESTMENT_ANALYST_SIMPLE = """You are an investment research analyst. Analyze the given company or sector and provide a concise investment thesis including key opportunities, risks, and outlook. Be specific and data-oriented."""


# =============================================================================
# PROMPT REGISTRY - LOCAL MAPPING
# =============================================================================

# Local prompt registry - maps prompt names to their content
PROMPT_REGISTRY = {
    "research_analyst": RESEARCH_ANALYST,
    "investment_analyst": investment_analyst,
    "investment_analyst_simple": INVESTMENT_ANALYST_SIMPLE,
}


# =============================================================================
# MLFLOW PROMPT REGISTRY API (Databricks Unity Catalog)
# =============================================================================

def get_prompt_registry_location() -> str:
    """Get the Unity Catalog location for prompt registry."""
    from .config import get_uc_location
    return get_uc_location()


def register_prompt(
    prompt_name: str,
    prompt_text: str = None,
    commit_message: str = None,
    tags: dict = None,
    set_latest_alias: bool = True
):
    """
    Register a prompt to MLflow Prompt Registry (appears in Prompts UI).
    
    Args:
        prompt_name: Name identifier for the prompt (will be prefixed with UC location)
        prompt_text: The prompt template (uses local registry if not provided)
        commit_message: Description of this version
        tags: Optional tags dict
        set_latest_alias: If True, sets the "latest" alias to this version
        
    Returns:
        The registered Prompt object
    """
    if prompt_text is None:
        prompt_text = PROMPT_REGISTRY.get(prompt_name)
        if prompt_text is None:
            raise ValueError(f"Unknown prompt: {prompt_name}")
    
    # Build full Unity Catalog path
    uc_location = get_prompt_registry_location()
    full_name = f"{uc_location}.{prompt_name}"
    
    # Register using MLflow genai API
    prompt = mlflow.genai.register_prompt(
        name=full_name,
        template=prompt_text,
        commit_message=commit_message or f"Register {prompt_name}",
        tags=tags or {"source": "local_registry"}
    )
    
    # Set the "latest" alias so the prompt can be loaded without specifying version
    if set_latest_alias:
        try:
            mlflow.genai.set_prompt_alias(full_name, "latest", prompt.version)
        except Exception as e:
            print(f"⚠ Could not set 'latest' alias: {e}")
    
    print(f"✓ Registered prompt '{full_name}' (version {prompt.version})")
    return prompt


def register_all_prompts(commit_message: str = None) -> dict:
    """
    Register all local prompts to MLflow Prompt Registry.
    
    Args:
        commit_message: Commit message for all prompts
        
    Returns:
        Dict mapping prompt names to their Prompt objects
    """
    results = {}
    for name, text in PROMPT_REGISTRY.items():
        prompt = register_prompt(
            name, 
            text, 
            commit_message=commit_message or f"Initial registration of {name}"
        )
        results[name] = prompt
    
    print(f"\n✓ Registered {len(results)} prompts to MLflow Prompt Registry")
    return results


def load_prompt(
    prompt_name: str,
    version: int = None,
    alias: str = None
):
    """
    Load a prompt from MLflow Prompt Registry.
    
    Args:
        prompt_name: Name of the prompt (without UC prefix)
        version: Specific version number to load
        alias: Alias to load (e.g., "production", "staging")
        
    Returns:
        The Prompt object with .template attribute
    """
    uc_location = get_prompt_registry_location()
    full_name = f"{uc_location}.{prompt_name}"
    
    try:
        if version:
            prompt = mlflow.genai.load_prompt(f"{full_name}/{version}")
        elif alias:
            # Aliases require prompts:/ URI format
            prompt = mlflow.genai.load_prompt(f"prompts:/{full_name}@{alias}")
        else:
            # Load latest version
            prompt = mlflow.genai.load_prompt(full_name)
        
        print(f"✓ Loaded prompt '{full_name}' (version {prompt.version})")
        return prompt
    except Exception as e:
        print(f"⚠ Could not load from MLflow: {e}")
        print(f"  Falling back to local registry")
        return None


def set_prompt_alias(prompt_name: str, alias: str, version: int):
    """
    Set an alias for a prompt version (e.g., "production", "staging").
    
    Args:
        prompt_name: Name of the prompt
        alias: Alias name (e.g., "production")
        version: Version number to alias
    """
    uc_location = get_prompt_registry_location()
    full_name = f"{uc_location}.{prompt_name}"
    
    mlflow.genai.set_prompt_alias(full_name, alias, version)
    print(f"✓ Set alias '{alias}' → {full_name} version {version}")


def get_prompt(name: str, from_mlflow: bool = False, version: int = None) -> str:
    """
    Get a prompt by name.
    
    Args:
        name: Prompt name (e.g., "research_analyst", "investment_analyst")
        from_mlflow: If True, load from MLflow Prompt Registry
        version: Specific version to load (only used if from_mlflow=True)
        
    Returns:
        The prompt text/template
    """
    if from_mlflow:
        prompt = load_prompt(name, version=version)
        if prompt:
            return prompt.template
    
    # Fall back to local registry
    prompt = PROMPT_REGISTRY.get(name)
    if prompt is None:
        raise ValueError(f"Unknown prompt: {name}. Available: {list(PROMPT_REGISTRY.keys())}")
    return prompt
