"""Investment Analyst Model - Models from Code"""

import mlflow
from mlflow.models import set_model
from typing import TypedDict
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from databricks_langchain import ChatDatabricks

# Prompts embedded in model
RESEARCH_PROMPT = """You are a senior investment research analyst. Analyze the given investment topic and provide a structured analysis covering Market Position, Opportunities, Risks, and Outlook. Be quantitative where possible."""

DECISION_PROMPT = """You are a portfolio manager. Based on the research, make ONE decision:
1. LOOK TO INVEST - Compelling risk/reward
2. READ DEEPER - Needs more due diligence  
3. IGNORE - Unfavorable risk/reward

First line: Your decision. Second line: 2-3 sentence reasoning."""


class InvestmentState(TypedDict):
    investment_topic: str
    research_analysis: str
    decision: str
    reasoning: str


def create_pipeline():
    """Create the LangGraph pipeline."""
    llm = ChatDatabricks(endpoint="databricks-claude-3-7-sonnet", temperature=0.7)

    def research_analyst(state):
        messages = [
            SystemMessage(content=RESEARCH_PROMPT), 
            HumanMessage(content=f"Analyze: {state['investment_topic']}")
        ]
        return {"research_analysis": llm.invoke(messages).content}

    def investment_decision(state):
        messages = [
            SystemMessage(content=DECISION_PROMPT),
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
