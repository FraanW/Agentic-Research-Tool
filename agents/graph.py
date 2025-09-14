# agents/graph.py
import json
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from .research_agents import ResearchAgents
from rag.ingest import get_retriever
from websocket.manager import manager

class AgentState(TypedDict):
    idea: str
    client_id: str
    research_id: str
    context: str
    market_research: Optional[dict]
    feasibility: Optional[dict]
    competition_analysis: Optional[dict]
    licensing: Optional[dict]
    financial_risk: Optional[dict]
    summary: Optional[dict]

agents = ResearchAgents()

async def retrieve_context_node(state):
    print("---NODE: RETRIEVE CONTEXT---")
    await manager.send_personal_message({"type": "status", "agent": "RAG", "message": "Retrieving context..."}, state['client_id'])
    retriever = get_retriever(state['research_id'])
    retrieved_docs = await retriever.ainvoke(state['idea'])
    context = "\n".join([doc.page_content for doc in retrieved_docs])
    await manager.send_personal_message({"type": "status", "agent": "RAG", "message": "Context retrieved."}, state['client_id'])
    return {"context": context}

def create_agent_node(agent_name, agent_function):
    async def agent_node(state):
        print(f"---NODE: {agent_name.upper()}---")
        client_id = state['client_id']
        await manager.send_personal_message({"type": "status", "agent": agent_name, "message": f"Starting {agent_name.lower()} analysis..."}, client_id)
        context = state.get("context", "")
        if agent_name == "Financial_Risk" and state.get("market_research"):
            market_context = json.dumps(state.get("market_research", {}))
            context += "\n\nMarket Research Summary:\n" + market_context
        result = await agent_function()(state['idea'], context)
        await manager.send_personal_message({"type": "result", **result}, client_id)
        return {agent_name.lower(): result}
    return agent_node

async def summary_node(state):
    print("---NODE: SUMMARY---")
    client_id = state['client_id']
    await manager.send_personal_message({"type": "status", "agent": "Master_Agent", "message": "Synthesizing final summary..."}, client_id)
    
    # ✅ FIXED: This logic is now more robust. It safely gets the 'response' from each
    # agent's result dictionary, providing an empty string if an agent's result is missing.
    # This directly solves the KeyError.
    summary_input = {
        "idea": state.get("idea", ""),
        "market_research": state.get("market_research", {}).get("response", ""),
        "feasibility": state.get("feasibility", {}).get("response", ""),
        "competition_analysis": state.get("competition_analysis", {}).get("response", ""),
        "licensing": state.get("licensing", {}).get("response", ""),
        "financial_risk": state.get("financial_risk", {}).get("response", ""),
    }
    
    result = await agents.summary_agent()(summary_input)
    await manager.send_personal_message({"type": "result", **result}, client_id)
    await manager.send_personal_message({"type": "end", "message": "Research complete."}, client_id)
    return {"summary": result}

# --- Build the Graph ---
workflow = StateGraph(AgentState)
workflow.add_node("retrieve_context", retrieve_context_node)
workflow.add_node("Market_Research", create_agent_node("Market_Research", agents.market_research_agent))
workflow.add_node("Feasibility", create_agent_node("Feasibility", agents.feasibility_agent))
workflow.add_node("Competition_Analysis", create_agent_node("Competition_Analysis", agents.competition_analysis_agent))
workflow.add_node("Financial_Risk", create_agent_node("Financial_Risk", agents.financial_risk_agent))
workflow.add_node("Licensing", create_agent_node("Licensing", agents.licensing_agent))
workflow.add_node("summarize", summary_node)

# --- Define the Workflow Edges ---
workflow.set_entry_point("retrieve_context")
workflow.add_edge("retrieve_context", "Market_Research")
workflow.add_edge("retrieve_context", "Feasibility")
workflow.add_edge("retrieve_context", "Competition_Analysis")
workflow.add_edge("retrieve_context", "Licensing")
workflow.add_edge("Market_Research", "Financial_Risk")

# ✅ FIXED: All final nodes must connect to the summary step.
workflow.add_edge("Feasibility", "summarize")
workflow.add_edge("Competition_Analysis", "summarize")
workflow.add_edge("Financial_Risk", "summarize")
workflow.add_edge("Licensing", "summarize")

workflow.add_edge("summarize", END)

# --- Compiled Graph Singleton ---
_checkpointer_cm = None
_checkpointer = None
compiled_graph = None

async def setup_app_graph():
    global compiled_graph, _checkpointer_cm, _checkpointer
    _checkpointer_cm = AsyncSqliteSaver.from_conn_string("research_db.sqlite")
    _checkpointer = await _checkpointer_cm.__aenter__()
    compiled_graph = workflow.compile(checkpointer=_checkpointer)

def get_app_graph():
    global compiled_graph
    return compiled_graph

def get_checkpointer():
    global _checkpointer
    return _checkpointer

async def close_app_graph():
    global _checkpointer_cm
    if _checkpointer_cm:
        await _checkpointer_cm.__aexit__(None, None, None)