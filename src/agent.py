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

from .config import get_llm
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


def create_pipeline():
    """Create the investment analysis LangGraph pipeline."""
    logger.info("Creating pipeline...")
    llm = get_llm()
    research_prompt = get_prompt("research_analyst")
    decision_prompt = get_prompt("decision_maker")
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


# Create pipeline instance
_pipeline = None

def get_pipeline():
    """Get or create the pipeline (singleton)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = create_pipeline()
    return _pipeline


@mlflow.trace
def investment_agent(topic: str) -> dict:
    """
    Investment analysis agent.
    
    Args:
        topic: Investment topic to analyze (e.g., "Apple Inc (AAPL)")
        
    Returns:
        Dict with response, decision, reasoning, and analysis
    """
    logger.info(f">>> AGENT START: {topic}")
    start = time.time()
    
    pipeline = get_pipeline()
    logger.info("Pipeline ready, invoking...")
    
    result = pipeline.invoke({
        "investment_topic": topic,
        "research_analysis": "",
        "decision": "",
        "reasoning": ""
    })
    
    logger.info(f">>> AGENT COMPLETE in {time.time() - start:.1f}s")
    
    return {
        "response": f"{result['decision']}\n\n{result['reasoning']}",
        "decision": result["decision"],
        "reasoning": result["reasoning"],
        "analysis": result["research_analysis"]
    }
