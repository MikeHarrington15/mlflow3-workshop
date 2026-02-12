"""
Investment Analysis Agent

Shared agent definition used across notebooks for versioning and evaluation.
"""

import mlflow
import logging
import time
from typing import TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from .config import get_llm, get_uc_location
from .prompts import get_prompt

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class InvestmentState(TypedDict):
    """State for investment analysis pipeline."""
    investment_topic: str
    research_analysis: str
    decision: str
    reasoning: str


def create_pipeline(research_prompt: str, decision_prompt: str):
    """Create the investment analysis LangGraph pipeline.
    
    Args:
        research_prompt: The research analyst prompt text
        decision_prompt: The decision maker prompt text
    """
    logger.info("Creating pipeline...")
    llm = get_llm()
    logger.info("Pipeline components loaded")
    
    def research_analyst(state: InvestmentState) -> InvestmentState:
        logger.info(f"[RESEARCH] Starting analysis for: {state['investment_topic']}")
        start = time.time()
        messages = [
            SystemMessage(content=research_prompt), 
            HumanMessage(content=f"Analyze: {state['investment_topic']}")
        ]
        logger.info("[RESEARCH] Calling LLM...")
        result = llm.invoke(messages).content
        logger.info(f"[RESEARCH] Done in {time.time() - start:.1f}s ({len(result)} chars)")
        return {"research_analysis": result}

    def investment_decision(state: InvestmentState) -> InvestmentState:
        logger.info("[DECISION] Starting decision analysis...")
        start = time.time()
        messages = [
            SystemMessage(content=decision_prompt),
            HumanMessage(content=f"Research:\n\n{state['research_analysis']}")
        ]
        logger.info("[DECISION] Calling LLM...")
        response = llm.invoke(messages).content.strip().split('\n', 1)
        logger.info(f"[DECISION] Done in {time.time() - start:.1f}s")
        return {
            "decision": response[0].strip(), 
            "reasoning": response[1].strip() if len(response) > 1 else ""
        }

    # Build graph
    graph = StateGraph(InvestmentState)
    graph.add_node("research", research_analyst)
    graph.add_node("decision", investment_decision)
    graph.add_edge(START, "research")
    graph.add_edge("research", "decision")
    graph.add_edge("decision", END)
    
    return graph.compile()


def _load_prompt_from_registry(prompt_name: str, alias: str | None = None) -> str:
    """Load prompt from MLflow registry inside traced context.
    
    This links the prompt to the current trace for observability.
    Tries multiple approaches to load the prompt:
    1. If alias is given, try prompts:/{full_name}@{alias}
    2. Try to load with @latest alias
    3. Falls back to version search / local registry if not found
    """
    uc_location = get_uc_location()
    full_name = f"{uc_location}.{prompt_name}"
    alias_suffix = f"@{alias}" if alias else "@latest"

    try:
        prompt = mlflow.genai.load_prompt(f"prompts:/{full_name}{alias_suffix}")
        logger.info(f"[PROMPT] Loaded '{prompt_name}' v{prompt.version} from registry ({alias or 'latest'})")
        return prompt.template
    except Exception as e:
        if alias and alias != "latest":
            try:
                prompt = mlflow.genai.load_prompt(f"prompts:/{full_name}@latest")
                logger.info(f"[PROMPT] Loaded '{prompt_name}' v{prompt.version} from registry (fallback @latest)")
                return prompt.template
            except Exception:
                pass
        try:
            client = mlflow.MlflowClient()
            versions = client.search_prompt_versions(full_name, max_results=1, order_by=["version DESC"])
            if versions:
                latest_version = versions[0].version
                prompt = mlflow.genai.load_prompt(full_name, version=latest_version)
                logger.info(f"[PROMPT] Loaded '{prompt_name}' v{prompt.version} from registry (no alias)")
                return prompt.template
        except Exception as e2:
            logger.debug(f"[PROMPT] Could not search versions: {e2}")
        logger.warning(f"[PROMPT] Could not load from registry: {e}, using local")
        return get_prompt(prompt_name)


def _result_to_eval_output(result: dict) -> dict:
    """Normalize pipeline result to the eval output shape (response, decision, reasoning, analysis)."""
    return {
        "response": f"{result['decision']}\n\n{result.get('reasoning', '')}",
        "decision": result["decision"],
        "reasoning": result.get("reasoning", ""),
        "analysis": result.get("research_analysis", ""),
    }


@mlflow.trace
def investment_analyst_agent(
    topic: str,
    simple: bool = False,
    prompt_alias: str | None = None,
) -> dict:
    """
    Investment analysis agent for eval and ad-hoc calls.
    
    Args:
        topic: Investment topic to analyze (e.g., "Apple Inc (AAPL)")
        simple: If True, use single-prompt flow (no research step). If False, run research then decision.
        prompt_alias: Optional prompt registry alias (e.g. "simple") when using simple=True.
        
    Returns:
        Dict with response, decision, reasoning, and analysis (analysis empty when simple=True)
    """
    logger.info(f">>> AGENT START: {topic} (simple={simple})")
    start = time.time()
    llm = get_llm()

    if simple:
        decision_prompt = _load_prompt_from_registry(
            "investment_analyst", alias=prompt_alias
        )
        messages = [
            SystemMessage(content=decision_prompt),
            HumanMessage(content=f"Analyze and decide: {topic}"),
        ]
        content = llm.invoke(messages).content.strip()
        lines = content.split("\n", 1)
        decision = lines[0].strip() if lines else ""
        reasoning = lines[1].strip() if len(lines) > 1 else ""
        result = {
            "research_analysis": "",
            "decision": decision,
            "reasoning": reasoning,
        }
    else:
        research_prompt = _load_prompt_from_registry("research_analyst")
        decision_prompt = _load_prompt_from_registry("investment_analyst")
        pipeline = create_pipeline(research_prompt, decision_prompt)
        logger.info("Pipeline ready, invoking...")
        result = pipeline.invoke({
            "investment_topic": topic,
            "research_analysis": "",
            "decision": "",
            "reasoning": "",
        })

    logger.info(f">>> AGENT COMPLETE in {time.time() - start:.1f}s")
    return _result_to_eval_output(result)


def investment_agent_eval_predict_fn(simple: bool = False, prompt_alias: str | None = None):
    """
    Return a predict_fn for mlflow.genai.evaluate().
    MLflow calls predict_fn(**inputs), so the inner function must take `topic` (the key in your eval dataset inputs).
    """
    def predict(topic: str) -> dict:
        return investment_analyst_agent(topic, simple=simple, prompt_alias=prompt_alias)
    return predict


# Backward compatibility: eval notebook and others may import this name
investment_agent = investment_analyst_agent
