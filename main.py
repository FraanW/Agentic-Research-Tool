# main.py
import asyncio
import uuid
import json
import aiosqlite  # <-- Import the database driver
from fastapi import FastAPI, WebSocket, UploadFile, File, Form, HTTPException
from fastapi.websockets import WebSocketDisconnect
from typing import List, Optional
import logging
from websocket.manager import manager
from schemas import RedoRequest
from rag.ingest import ingest_files
from agents.graph import setup_app_graph, close_app_graph, get_app_graph, get_checkpointer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
app = FastAPI(title="Stateful Multi-Agent Research API")

@app.on_event("startup")
async def startup_event():
    await setup_app_graph()

@app.on_event("shutdown")
async def shutdown_event():
    await close_app_graph()

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(client_id)

@app.post("/upload")
async def upload_documents(research_id: str = Form(...), files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    try:
        await ingest_files(files, research_id)
        return {"status": "success", "message": f"{len(files)} files ingested for research_id: {research_id}."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File ingestion failed: {e}")

# ✅ UPDATED: The new /start_research endpoint
@app.post("/start_research")
async def start_research(
    client_id: str = Form(...),
    idea: str = Form(...),
    files: Optional[List[UploadFile]] = File(None) # Files are now optional
):
    research_id = str(uuid.uuid4())

    # If files are provided, ingest them first
    if files:
        try:
            await ingest_files(files, research_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"File ingestion failed: {e}")

    # Then, start the research graph
    config = {"configurable": {"thread_id": research_id}}
    initial_state = {
        "idea": idea,
        "client_id": client_id,
        "research_id": research_id
    }
    asyncio.create_task(get_app_graph().ainvoke(initial_state, config=config))
    
    return {"status": "Research started", "research_id": research_id}

@app.post("/redo_research")
async def redo_research(request: RedoRequest):
    research_id = request.research_id
    config = {"configurable": {"thread_id": research_id}}
    try:
        current_state = await get_app_graph().aget_state(config)
        agent_to_rerun_key = request.agent_to_rerun.lower()
        if agent_to_rerun_key not in current_state.values:
            raise HTTPException(status_code=404, detail=f"Agent '{request.agent_to_rerun}' not found in research state.")
        update_payload = {agent_to_rerun_key: None}
        await get_app_graph().aupdate_state(config, update_payload)
        asyncio.create_task(get_app_graph().ainvoke(current_state.values, config=config))
        return {"status": f"Re-doing research for {request.agent_to_rerun}", "research_id": research_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to redo research: {e}")

# ✅ FIXED: Replaced the buggy alist() call with a direct, reliable database query.
@app.get("/research")
async def list_research():
    research_ids = []
    try:
        async with aiosqlite.connect("research_db.sqlite") as db:
            cursor = await db.execute("SELECT DISTINCT thread_id FROM checkpoints")
            rows = await cursor.fetchall()
            research_ids = [row[0] for row in rows]
    except Exception as e:
        # This can happen if the database file or table doesn't exist yet.
        print(f"Could not list research projects from DB: {e}")
        return {"research_ids": []}
        
    return {"research_ids": research_ids}


@app.get("/research/{research_id}")
async def get_research(research_id: str):
    try:
        graph = get_app_graph()
        config = {"configurable": {"thread_id": research_id}}
        state = await graph.aget_state(config)
        if not state or not state.values:
            raise HTTPException(status_code=404, detail="Research not found")

        def clean_content(data):
            if isinstance(data, str):
                try: return json.loads(data)
                except json.JSONDecodeError: return data
            return data
        return {
            "research_id": research_id,
            "state": "DONE",
            "values": clean_content(state.values)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch research: {str(e)}")

@app.get("/")
def read_root():
    return {"message": "Stateful Multi-Agent Research Backend is running. Visit /docs for API."}