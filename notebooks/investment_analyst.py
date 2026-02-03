"""Investment Analyst Model - Models from Code

This model loads prompts from MLflow Prompt Registry at inference time,
which links the prompt versions to each trace for observability.
"""

import os
import mlflow
from mlflow.models import set_model
from typing import TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from databricks_langchain import ChatDatabricks

# Unity Catalog location for prompts (configured via environment or default)
UC_LOCATION = os.environ.get("PROMPT_REGISTRY_UC_LOCATION", "statestreet_demos.mlflow_demo")

# Prompt names in the registry
RESEARCH_PROMPT_NAME = "research_analyst"
DECISION_PROMPT_NAME = "investment_analyst"

# Fallback prompts if registry is unavailable
FALLBACK_RESEARCH_PROMPT = """You are a senior investment research analyst. Analyze the given investment topic and provide a structured analysis covering Market Position, Opportunities, Risks, and Outlook. Be quantitative where possible."""

FALLBACK_DECISION_PROMPT = """You are a portfolio manager. Based on the research, make ONE decision:
1. LOOK TO INVEST - Compelling risk/reward
2. READ DEEPER - Needs more due diligence  
3. IGNORE - Unfavorable risk/reward

First line: Your decision. Second line: 2-3 sentence reasoning."""


class InvestmentState(TypedDict):
    investment_topic: str
    research_analysis: str
    decision: str
    reasoning: str


def load_prompt_from_registry(prompt_name: str, fallback: str) -> str:
    """Load prompt from MLflow registry with fallback."""
    full_name = f"{UC_LOCATION}.{prompt_name}"
    try:
        # Try to load with @latest alias first (requires prompts:/ URI format)
        prompt = mlflow.genai.load_prompt(f"prompts:/{full_name}@latest")
        return prompt.template
    except Exception:
        try:
            # Fallback: search for latest version directly
            client = mlflow.MlflowClient()
            versions = client.search_prompt_versions(full_name, max_results=1, order_by=["version DESC"])
            if versions:
                prompt = mlflow.genai.load_prompt(full_name, version=versions[0].version)
                return prompt.template
        except Exception:
            pass
        return fallback


def create_pipeline():
    """Create the LangGraph pipeline with prompts from registry."""
    llm = ChatDatabricks(endpoint="databricks-claude-3-7-sonnet", temperature=0.7)

    # Load prompts from MLflow registry
    research_prompt = load_prompt_from_registry(RESEARCH_PROMPT_NAME, FALLBACK_RESEARCH_PROMPT)
    decision_prompt = load_prompt_from_registry(DECISION_PROMPT_NAME, FALLBACK_DECISION_PROMPT)

    def research_analyst(state):
        messages = [
            SystemMessage(content=research_prompt), 
            HumanMessage(content=f"Analyze: {state['investment_topic']}")
        ]
        return {"research_analysis": llm.invoke(messages).content}

    def investment_decision(state):
        messages = [
            SystemMessage(content=decision_prompt),
            HumanMessage(content=f"Research:\n\n{state['research_analysis']}")
        ]
        response = llm.invoke(messages).content.strip().split('\n', 1)
        return {
            "decision": response[0].strip(), 
            "reasoning": response[1].strip() if len(response) > 1 else ""
        }

    graph = StateGraph(InvestmentState)
    graph.add_node("research", research_analyst)
    graph.add_node("decision", investment_decision)
    graph.add_edge(START, "research")
    graph.add_edge("research", "decision")
    graph.add_edge("decision", END)

    return graph.compile()


# Create and register the model
pipeline = create_pipeline()
set_model(pipeline)
