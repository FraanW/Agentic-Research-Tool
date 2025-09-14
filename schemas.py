# schemas.py
from pydantic import BaseModel
from typing import Optional

# class NewResearchRequest(BaseModel):
#     client_id: str
#     idea: str
# NewResearchRequest is no longer needed for the start_research endpoint

class RedoRequest(BaseModel):
    research_id: str
    agent_to_rerun: str
    new_instructions: Optional[str] = None
    # client_id is also not strictly needed here if you handle it differently