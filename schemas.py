"""
JobPilot — Shared Data Contracts
=================================
Pydantic models used by BOTH the FastAPI layer (main.py) and the agent
layer (agents.py).

Why this file exists: main.py imports agents.py (to use the agent classes).
ScraperAgent (in agents.py) needs to build Job objects. If Job stayed
defined in main.py, agents.py importing it back would be a circular
import. Putting shared schemas here breaks that cycle — both files import
from schemas.py, and schemas.py imports from neither of them.
"""

from pydantic import BaseModel, Field


class Job(BaseModel):
    id: str = Field(..., description="Stable identifier for this listing (SerpApi's job_id)")
    co: str = Field(..., description="Company name")
    loc: str = Field(..., description="Location")
    role: str
    tags: list[str] = Field(default_factory=list)
    match: int = Field(..., ge=0, le=100)
    src: str = Field(..., description="Source board (Greenhouse, Comeet, ZipRecruiter, ...)")
    url: str
    direct: bool = Field(..., description="True = direct posting/apply link, False = search page")
    color: str = Field(..., description="Hex color for the company avatar")
    sent: bool = False
    requirements: dict = Field(
        default_factory=dict,
        description="Structured job requirements. Phase 5: ScraperAgent fills this with "
        "{'raw_description': ...}; a future RequirementsExtractorAgent will turn that raw "
        "text into the fuller structured shape (required_skills, preferred_skills, etc).",
    )
