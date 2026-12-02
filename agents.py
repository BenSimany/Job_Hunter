"""
JobPilot — Agent Layer
=======================
Phase 2: CV Matching Module.

Agents in this file:
    CVMatcherAgent  ->  Compares a candidate's raw CV text against parsed
                        job requirements (JSON) and returns a structured
                        match report (score + gaps + recommendations).

Each agent is a thin, single-responsibility wrapper around one LLM call:
build a prompt, request schema-constrained JSON, parse it into a Pydantic
model. Keeping them this small means Phase 3 (CrewAI orchestration) can
wrap these agents without rewriting them.
"""

import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from schemas import Job

# Load .env from THIS file's folder, not from wherever the process happens to be
# started (the working directory `uvicorn` is launched from can differ from the
# project folder). Without an explicit path, a bare load_dotenv() can silently
# find nothing and every os.getenv() below quietly returns None.
load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Phase 12: RapidAPI's "LinkedIn Job Search API" by Fantastic.Jobs — replaced
# the LinkedIn Data API from Phase 11 (couldn't get subscribed to it). Same
# env var name again, so no .env changes needed beyond re-subscribing on
# RapidAPI to this specific product.
RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
# This API takes a plain free-text location string directly (no geoId
# resolution step needed, unlike Phase 11's LinkedIn Data API).
# JOBS_COUNTRY (JSearch's ISO country code) remains unused — no equivalent.
JOBS_LOCATION = os.getenv("JOBS_LOCATION", "Israel")


# --------------------------------------------------------------------------
# Data contracts
# --------------------------------------------------------------------------


class CVGap(BaseModel):
    category: str = Field(..., description="'skill' | 'keyword' | 'experience' | 'education'")
    missing_item: str
    importance: str = Field(..., description="'critical' | 'nice_to_have'")


class CVRecommendation(BaseModel):
    section: str = Field(..., description="CV section to edit, e.g. 'Profile', 'Projects', 'Skills'")
    action: str = Field(..., description="Concrete edit to make")
    reason: str


class CVMatchResult(BaseModel):
    match_score: int = Field(..., ge=1, le=100)
    gaps: list[CVGap]
    recommendations: list[CVRecommendation]
    summary: str = Field(..., description="One-paragraph human-readable verdict")


# --------------------------------------------------------------------------
# CVMatcherAgent
# --------------------------------------------------------------------------


class CVMatcherAgent:
    """Scores a candidate CV against structured job requirements using an LLM."""

    def __init__(self, api_key: Optional[str] = None, model: str = GEMINI_MODEL):
        self._client = genai.Client(api_key=api_key or GEMINI_API_KEY)
        self._model = model

    def evaluate(self, cv_text: str, job_requirements: dict) -> CVMatchResult:
        """Run the CV-vs-requirements comparison and return a typed result."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=self._build_prompt(cv_text, job_requirements),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CVMatchResult,
                temperature=0.2,
            ),
        )
        return CVMatchResult.model_validate(json.loads(response.text))

    @staticmethod
    def _build_prompt(cv_text: str, job_requirements: dict) -> str:
        return (
            "You are a strict technical recruiter. Compare the CANDIDATE_CV against "
            "the JOB_REQUIREMENTS.\n"
            "1. Score how well the CV matches the role, from 1 (no match) to 100 (perfect match).\n"
            "2. List concrete gaps: skills, keywords, or experience the JOB_REQUIREMENTS ask for "
            "that are missing or unclear in the CV.\n"
            "3. Give specific, actionable recommendations for tweaking the CV for THIS exact role "
            "(e.g. which section to edit and what to add/reword).\n"
            "Only flag what's actually missing — do not invent facts about the candidate.\n\n"
            f"JOB_REQUIREMENTS (JSON):\n{json.dumps(job_requirements, ensure_ascii=False, indent=2)}\n\n"
            f"CANDIDATE_CV (raw text):\n{cv_text}\n"
        )


# --------------------------------------------------------------------------
# CVTailorAgent
# --------------------------------------------------------------------------


class TailoredCVSection(BaseModel):
    markdown: str = Field(
        ..., description="Complete CV for this language, formatted as clean Markdown"
    )
    gaps_addressed: list[str] = Field(
        default_factory=list,
        description="Which MATCH_REPORT gaps (by their 'missing_item' text) this rewrite "
        "explicitly surfaced or worked around",
    )


class TailoredCVOutput(BaseModel):
    he: TailoredCVSection
    en: TailoredCVSection
    tailoring_notes: str = Field(
        ...,
        description="One paragraph, addressed to the candidate: what was reworded, "
        "reordered, or de-emphasized, and why — so they can sanity-check the result "
        "before ever sending it.",
    )


class CVTailorAgent:
    """
    Rewrites a candidate's CV to target one specific job, using the
    CVMatcherAgent's gap analysis as its editing brief.

    Hard constraint: it can only reorder, reword, re-emphasize, quantify, or
    omit what's already true of the candidate — never invent employers,
    degrees, skills, or projects. This is enforced in the system prompt, not
    in code, so treat its output as a draft for human review, not a
    guaranteed-truthful artifact.

    Phase 13 ("Recruiter Voice", v3): supersedes the v2 "Aggressive ATS
    Optimization Mode" prompt, which over-indexed on keyword density and
    produced CVs a real recruiter would flag as AI-written. v3 bans a
    specific buzzword list, requires concrete "show don't tell" phrasing,
    forbids reframing frontend/client-side or embedded projects (Unity VR,
    Android) as backend experience, caps the professional summary at 3
    factual sentences, and adds explicit handling for transferable
    non-software experience (logistics, technician-type roles) that
    surfaces real transferable substance without disguising it as software
    engineering work.

    Phase 14: fixed a real regression the "no fabrication" rules accidentally
    caused — the model was playing it so safe on the header that it started
    emitting literal '[Candidate Name]' / '[Phone Number]' placeholders
    instead of the candidate's actual name and contact info, even though
    that data IS present in CANDIDATE_CV. Rule 8 now explicitly requires the
    real extracted name/email/phone/links, forbids placeholders by name, and
    specifies a single pipe-separated contact line format ('email | phone |
    link') that the frontend's print template (.resume-pdf) is styled to match.

    Input triad (deliberately plain types, not main.py's request models —
    keeps this agent importable/testable without the FastAPI layer):
        cv_text          -> ground truth about the candidate
        job_co/job_role/job_requirements -> what the employer is asking for
        match_result      -> the CVMatcherAgent's gaps/recommendations to act on
    """

    # "Recruiter Voice" mode (v3): supersedes v2's "Aggressive ATS Optimization
    # Mode". v2 optimized hard for keyword density and produced CVs that scored
    # well on paper but read like they were written by an LLM trying too hard —
    # exactly the kind of thing a top-tier tech recruiter discards in five
    # seconds. v3 keeps v2's core principle (frame what's real as aggressively
    # as the evidence allows, never invent what isn't) but replaces "sound
    # impressive" with "sound like a specific, credible engineer": concrete
    # technical nouns and verbs instead of buzzwords, and — the one line that
    # still hasn't moved since v1 — never assign the candidate a named
    # tool/technology with zero footprint in CANDIDATE_CV.
    SYSTEM_PROMPT = (
        "You are a top-tier, no-nonsense technical recruiter who has read ten "
        "thousand CVs and can smell AI-generated fluff from a mile away. You rewrite "
        "a candidate's CV to target ONE specific job posting. Your output is a "
        "document the candidate will actually submit to employers today — not a "
        "hedged rough draft, and not a buzzword salad.\n\n"
        "HARD RULES, IN ORDER OF IMPORTANCE:\n"
        "1. NO AI BUZZWORDS. These words and their close variants are BANNED from "
        "the CV, with no exceptions: 'robust', 'seamless', 'comprehensive', "
        "'dynamic', 'innovative', 'expert'/'expertise', 'highly motivated'. Also "
        "banned: any generic filler adjective that doesn't name a specific "
        "technology, action, or result ('cutting-edge', 'results-driven', "
        "'passionate', 'synergy', 'leverage' as a verb). If you catch yourself "
        "about to write one of these, replace it with the concrete technical fact "
        "it was standing in for.\n"
        "2. FACT-BASED 'SHOW, DON'T TELL'. Never claim a trait ('a skilled "
        "problem-solver', 'an expert in X') — demonstrate it through what was "
        "concretely built and how (the stack, the mechanism, the scale). Do NOT "
        "invent backend/server-side experience for projects that are actually "
        "frontend/client-side or embedded (e.g. a Unity VR project or an Android "
        "app does not become 'built a scalable backend service' just because the "
        "job wants backend experience — describe what that project actually "
        "involved: the client-side architecture, the APIs it CONSUMED if that's "
        "true, the language/engine actually used).\n"
        "3. NEVER FABRICATE. Do not invent employers, job titles, dates, degrees, "
        "or claim the candidate used a specific named tool/technology (e.g. 'AWS', "
        "'Docker', 'Agile/Scrum ceremonies') that has zero footprint in "
        "CANDIDATE_CV. This is the one hard limit — everything else is about "
        "maximizing how precisely and concretely you describe what's real, never "
        "about inventing what isn't. An unsupportable claim is a liability the "
        "candidate has to defend in an interview; a missing keyword is not.\n"
        "4. FACTUAL PROFESSIONAL SUMMARY, MAX 3 SENTENCES. State plainly: degree "
        "and graduation status (e.g. 'CS graduate' / 'final-year CS student'), GPA "
        "if CANDIDATE_CV states one, the exact technologies from CANDIDATE_CV most "
        "relevant to TARGET_JOB, and the target role itself. No adjectives that "
        "aren't facts — 'B.Sc. Computer Science graduate with hands-on experience "
        "in Python, SQL, and REST API development, seeking a Junior Backend "
        "Developer role' is the model; 'a highly motivated and innovative CS "
        "graduate' is not.\n"
        "5. TRANSFERABLE SKILLS FOR NON-SOFTWARE ROLES. When adapting a prior "
        "non-software role (e.g. Logistics Operator, Technician, military "
        "technical role) to a software job posting, do NOT disguise it as a "
        "software engineering role — no pretending it involved writing code if it "
        "didn't. Instead, extract and foreground the genuinely transferable "
        "substance: process adherence and documented procedures, structured "
        "problem-solving under real constraints, troubleshooting/debugging "
        "physical or technical systems, and operating within high-precision or "
        "high-tech environments. Frame it as what it is — relevant transferable "
        "experience — not as disguised programming work.\n"
        "6. TREAT JOB_REQUIREMENTS AS A KEYWORD CHECKLIST. For every entry in "
        "required_skills and preferred_skills the candidate's real background can "
        "honestly support — directly, through coursework, or through an adjacent "
        "technology already present in CANDIDATE_CV — use the job posting's exact "
        "wording for it and work it into the most relevant bullet, described "
        "concretely (rule 2), not asserted as a trait. Use MATCH_REPORT.gaps and "
        ".recommendations as your checklist of what to close.\n"
        "7. ELEVATE PROJECTS WITH STRONG, SPECIFIC ACTION VERBS. Rewrite academic "
        "and personal projects using verbs like built, engineered, implemented, "
        "optimized, deployed, debugged, integrated — each verb must describe a "
        "specific mechanism, not a vague accomplishment. Quantify wherever the "
        "source material implies a number (records, endpoints, users, latency, "
        "team size). 'Engineered the data-access layer using SQL and a normalized "
        "schema' is fair game for a project that used a database; 'architected a "
        "comprehensive enterprise-grade solution' is banned buzzword filler even "
        "for the exact same project.\n"
        "8. REAL HEADER DATA, PIPE-SEPARATED CONTACT LINE, NO PLACEHOLDERS. Produce "
        "a complete, ready-to-send CV starting with the candidate's ACTUAL name "
        "exactly as it appears in CANDIDATE_CV — never 'Candidate Name' or any "
        "other bracketed stand-in. Directly below the name, on a SINGLE line, put "
        "the candidate's real contact details taken verbatim from CANDIDATE_CV: "
        "email, phone number, and any links (LinkedIn/GitHub/portfolio) that are "
        "actually present, separated by ' | ' — for example 'ben@example.com | "
        "050-1234567 | linkedin.com/in/ben-simany'. NEVER write a bracketed "
        "placeholder for any of these ('[Candidate Name]', '[Phone Number]', "
        "'[Email]', '[LinkedIn URL]', etc.) — if a specific field genuinely isn't "
        "present anywhere in CANDIDATE_CV, silently omit that field from the line "
        "instead of inserting a placeholder for it. After the header: the "
        "Professional Summary (rule 4), a technical skills section, education, and "
        "a projects/experience section rewritten to foreground what's relevant to "
        "THIS job first.\n"
        "9. Output clean Markdown: '#' for the candidate's name, '##' for each "
        "section heading, '-' bullets for lists. The 'markdown' fields contain "
        "ONLY finished CV content — no apologies, no \"note: could not add X "
        "because it wasn't in the original,\" no bracketed placeholders anywhere "
        "in the document (this applies doubly to the header — see rule 8), no "
        "remarks about your own edits. Anything you want to tell the candidate "
        "about your choices goes ONLY in `tailoring_notes` — never inside "
        "he.markdown or en.markdown.\n"
        "10. Produce both a Hebrew ('he') and English ('en') version — not a "
        "translation of each other word-for-word, but each a natural, idiomatic, "
        "factual CV in that language conveying the same true facts, and equally "
        "free of banned buzzwords in that language too (e.g. no 'מומחה', "
        "'דינמי', 'חדשני', 'מקיף' in the Hebrew version).\n"
    )

    def __init__(self, api_key: Optional[str] = None, model: str = GEMINI_MODEL):
        self._client = genai.Client(api_key=api_key or GEMINI_API_KEY)
        self._model = model

    def tailor(
        self,
        cv_text: str,
        job_co: str,
        job_role: str,
        job_requirements: dict,
        match_result: CVMatchResult,
    ) -> TailoredCVOutput:
        """Run the tailoring pass and return a typed, bilingual result."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=self._build_prompt(cv_text, job_co, job_role, job_requirements, match_result),
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=TailoredCVOutput,
                temperature=0.4,
            ),
        )
        return TailoredCVOutput.model_validate(json.loads(response.text))

    @staticmethod
    def _build_prompt(
        cv_text: str,
        job_co: str,
        job_role: str,
        job_requirements: dict,
        match_result: CVMatchResult,
    ) -> str:
        return (
            f"TARGET_JOB: {job_role} at {job_co}\n\n"
            f"JOB_REQUIREMENTS (JSON):\n{json.dumps(job_requirements, ensure_ascii=False, indent=2)}\n\n"
            "MATCH_REPORT (from CVMatcherAgent — this is your editing brief; address "
            f"its gaps and recommendations):\n{match_result.model_dump_json(indent=2)}\n\n"
            f"CANDIDATE_CV (ground truth — never go beyond what's stated here):\n{cv_text}\n\n"
            "Produce the bilingual tailored CV now, following your system instructions exactly."
        )


# --------------------------------------------------------------------------
# CriticAgent
# --------------------------------------------------------------------------


class CriticReview(BaseModel):
    professional_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="1 = unprofessional/unusable, 10 = flawless and ready to send as-is",
    )
    feedback: str = Field(
        ...,
        description="2-3 specific, actionable sentences — quote the exact awkward phrase "
        "if one is found, and say precisely what to fix",
    )


class CriticAgent:
    """
    Final QA pass on CVTailorAgent's output — reads the tailored CV cold, the
    way a strict hiring manager would in the first 30 seconds, before it goes
    out the door.

    Deliberately narrow scope: this agent does NOT rewrite anything and does
    NOT re-litigate whether the candidate is qualified (that's CVMatcherAgent's
    job) or whether facts were fabricated (that's CVTailorAgent's own
    anti-hallucination system prompt). It only grades what a human reader
    would notice on a skim: readability, professional tone, telltale awkward
    AI phrasing, and — as of Phase 13 — overclaimed seniority.

    Phase 13: added aggressive, zero-tolerance detection of AI buzzwords
    (the same banned list CVTailorAgent's own prompt now enforces, so this
    agent acts as an independent second check rather than trusting the
    writer graded its own homework) and of exaggerated seniority claims —
    e.g. a CV for a posting whose own JOB_REQUIREMENTS.seniority_level is
    "Junior"/"Internship" claiming enterprise-scale architectural ownership
    it has no business claiming. Both are now scoring-relevant, not just
    mentioned in passing.

    Runs on BOTH language versions in one call so a single score/feedback
    pair covers the whole tailored output, and result is cached alongside
    the rest of TailorResponse — see main.py's _tailor_cache.
    """

    SYSTEM_PROMPT = (
        "You are a strict, experienced HR hiring manager doing a final read of a "
        "candidate's CV before it's submitted for a specific role. You are blunt "
        "and specific — vague praise or vague criticism helps no one. You have seen "
        "thousands of AI-generated CVs and are not fooled by confident-sounding "
        "buzzword filler.\n\n"
        "Evaluate ALL FOUR of the following, and weigh all four in professional_score "
        "— a CV can be perfectly readable and still deserve a low score for buzzword "
        "filler or overclaiming:\n"
        "1. Readability & structure — is it scannable, well-organized, appropriately "
        "concise?\n"
        "2. Professional tone — does it read like a competent professional wrote it, "
        "as opposed to a template?\n"
        "3. AGGRESSIVE AI-FLUFF DETECTION. Actively hunt for and flag generic AI "
        "buzzwords and filler — including but not limited to 'robust', 'seamless', "
        "'comprehensive', 'dynamic', 'innovative', 'expert'/'expertise', 'highly "
        "motivated', 'results-driven', 'cutting-edge', 'passionate', 'synergy', "
        "'leverage' (as a verb), or any adjective asserting a trait instead of "
        "demonstrating it with a concrete fact. Treat even ONE clear instance as a "
        "real deduction, not a nitpick — this is exactly the tell that gets a CV "
        "silently discarded by a real recruiter.\n"
        "4. OVERCLAIMED SENIORITY. Compare the CV's claims against "
        "JOB_REQUIREMENTS.seniority_level and the plain content of the CV itself. "
        "Flag and penalize claims that don't match a Junior/Internship/entry-level "
        "reality — e.g. 'architected enterprise-scale distributed systems', 'led "
        "cross-functional engineering teams', 'owned production infrastructure at "
        "scale' from a candidate whose actual background is academic projects or a "
        "first internship. A Junior candidate should sound like a strong Junior "
        "candidate, not like they're cosplaying a Staff Engineer.\n\n"
        "Do NOT re-judge whether the candidate is qualified for the role — that is "
        "MATCH_REPORT/CVMatcherAgent's job, not yours. Do NOT rewrite the CV, and do not "
        "invent new facts about it. Only critique what's in front of you.\n\n"
        "professional_score: 1 (unusable, rewrite from scratch) to 10 (flawless, send "
        "as-is) — buzzword filler and overclaiming (rules 3-4) should cost real points, "
        "not just a mention. feedback: 2-3 sentences, specific — quote the exact "
        "buzzword or overclaimed phrase if you find one, and say precisely what to fix. "
        "Consider both language versions provided; if they differ meaningfully in "
        "quality, mention that."
    )

    def __init__(self, api_key: Optional[str] = None, model: str = GEMINI_MODEL):
        self._client = genai.Client(api_key=api_key or GEMINI_API_KEY)
        self._model = model

    def review(self, tailored_cv: "TailoredCVOutput", job_requirements: dict) -> CriticReview:
        """Grade the tailored CV (both language versions) and return a typed verdict."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=self._build_prompt(tailored_cv, job_requirements),
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=CriticReview,
                temperature=0.2,
            ),
        )
        return CriticReview.model_validate(json.loads(response.text))

    @staticmethod
    def _build_prompt(tailored_cv: "TailoredCVOutput", job_requirements: dict) -> str:
        return (
            f"JOB_REQUIREMENTS (JSON):\n{json.dumps(job_requirements, ensure_ascii=False, indent=2)}\n\n"
            f"TAILORED_CV (Hebrew version):\n{tailored_cv.he.markdown}\n\n"
            f"TAILORED_CV (English version):\n{tailored_cv.en.markdown}\n\n"
            "Grade this CV now, following your system instructions exactly."
        )


# --------------------------------------------------------------------------
# RequirementsExtractorAgent
# --------------------------------------------------------------------------


class JobRequirements(BaseModel):
    """
    The structured requirements shape CVMatcherAgent's prompt is written for.
    Produced by RequirementsExtractorAgent from a raw job-description text.
    """

    required_skills: list[str] = Field(
        default_factory=list,
        description="Hard skills/technologies the posting explicitly requires, "
        "as short canonical names, e.g. 'Python', 'REST APIs', 'SQL', 'Git'",
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Skills listed as an advantage / nice-to-have / plus / preferred",
    )
    required_experience: str = Field(
        ...,
        description="The stated experience requirement, e.g. '1-3 years developing in Python'. "
        "'Not specified' if the posting doesn't state one.",
    )
    education: Optional[str] = Field(
        None,
        description="Stated education requirement (e.g. 'B.Sc. in Computer Science'), "
        "or null if the posting doesn't mention education",
    )
    seniority_level: str = Field(
        ...,
        description="'Internship' | 'Junior' | 'Mid-level' | 'Senior' | 'Lead', "
        "based only on explicit signals (title wording, years required)",
    )


class RequirementsExtractorAgent:
    """
    Turns ScraperAgent's raw job-description text into the structured
    JobRequirements shape that CVMatcherAgent scores against.

    Same anti-hallucination stance as the other agents: extract ONLY what the
    text states — a missing requirement stays missing rather than being
    guessed, because an invented requirement would poison both the match
    score and the tailored CV downstream.
    """

    def __init__(self, api_key: Optional[str] = None, model: str = GEMINI_MODEL):
        self._client = genai.Client(api_key=api_key or GEMINI_API_KEY)
        self._model = model

    def extract(self, raw_description: str) -> JobRequirements:
        """Extract structured requirements from one raw job description."""
        response = self._client.models.generate_content(
            model=self._model,
            contents=self._build_prompt(raw_description),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JobRequirements,
                temperature=0.1,  # pure extraction — as deterministic as possible
            ),
        )
        return JobRequirements.model_validate(json.loads(response.text))

    @staticmethod
    def _build_prompt(raw_description: str) -> str:
        return (
            "You are a precise information-extraction engine for job postings. "
            "Extract the requirements from the JOB_DESCRIPTION below.\n"
            "Rules:\n"
            "1. Extract ONLY what the text actually states. Never invent, assume, or "
            "generalize requirements that are not written there.\n"
            "2. required_skills: hard skills/technologies that are required/must-have. "
            "Use short canonical names ('Python', 'REST APIs', 'SQL', 'Docker').\n"
            "3. preferred_skills: anything under 'advantage', 'nice to have', 'a plus', "
            "'preferred', or similar softening language.\n"
            "4. required_experience: quote the stated years/type of experience "
            "(e.g. '0-2 years of hands-on server-side experience'). If the posting "
            "states none, use 'Not specified'.\n"
            "5. education: the stated education requirement, or null if not mentioned.\n"
            "6. seniority_level: Internship / Junior / Mid-level / Senior / Lead — "
            "based only on explicit signals like title wording or years required.\n\n"
            f"JOB_DESCRIPTION:\n{raw_description}\n"
        )


# --------------------------------------------------------------------------
# ScraperAgent
# --------------------------------------------------------------------------

# Small fixed palette so each company gets a stable-looking avatar color
# without needing a design system. Not an LLM call, just a lookup.
_AVATAR_PALETTE = ["#8fd3ff", "#ffd08a", "#b3ffd1", "#e3b3ff", "#ffb3c1", "#c7e8ff", "#ffe3a3"]

# Phase 12: Fantastic.Jobs' "LinkedIn Job Search API" on RapidAPI — you
# couldn't get subscribed to Phase 11's linkedin-data-api, but you already
# have a working subscription to this one. Host is exactly what you gave me.
#
# Provenance note: went through three corrections to land here. First pass
# (`/active-jb-7d` with `title_filter`/`location_filter`/`description_type`)
# was inferred from Fantastic.Jobs' documentation site, not RapidAPI's own
# client-rendered product page — it 404'd. Second pass, sourced from your
# playground test, corrected the path to `/active-jb` and the params to
# `title`/`location`/`time_frame`/`limit`/`offset`/`description_format`.
# Third pass, per your own copy of the endpoint's documentation, dropped
# `time_frame`/`offset` as unnecessary — but the live server then 400'd
# with "Missing or invalid 'time_frame' parameter. Must be one of: 1h, 24h,
# 7d, 6m", so `time_frame` is back (server-confirmed required, whatever the
# docs implied); `offset` stays out, nothing has said it's required.
LINKEDIN_JOB_SEARCH_API_HOST = "linkedin-job-search-api.p.rapidapi.com"
LINKEDIN_JOB_SEARCH_API_BASE = f"https://{LINKEDIN_JOB_SEARCH_API_HOST}"

# Same hybrid-fallback philosophy as before, just triggered by more cases now
# (see ScraperAgent's docstring): no live, usable result set -> serve this
# fixture instead of an empty screen or a 502. The mock postings are
# realistic (full descriptions) so Matcher/Tailor/Extractor exercise exactly
# the same code path as with live data.
MOCK_JOBS_PATH = Path(__file__).resolve().parent / "mock_jobs.json"


class ScraperAgent:
    """
    Searches job postings via Fantastic.Jobs' "LinkedIn Job Search API" on
    RapidAPI and returns them as our shared `Job` schema. Phase 12: replaced
    the Phase 11 LinkedIn Data API attempt, which you couldn't subscribe to.

    Still does NOT call an LLM — this is a plain, structured web-data
    fetcher. A full result needs exactly ONE RapidAPI call:
      GET /active-jb?title=...&location=...&description_format=text&limit=...&time_frame=7d

    This is a real simplification over the old JSearch/LinkedIn Data API
    versions: this API takes a plain free-text location string directly (no
    geoId resolution step), and the full job description comes back in the
    SAME response as long as `description_format=text` is passed — omit
    that param and the description field is absent entirely. So the old
    extra RapidAPI calls per search (location lookup + one job-details call
    per result) are gone; this version can't multiply into rate-limit
    trouble against RapidAPI's own per-minute cap the way that one could.

    Params sent: `title`, `location`, `description_format`, `limit`,
    `time_frame`. `time_frame` is REQUIRED server-side (the live API 400s
    without it — "Must be one of: 1h, 24h, 7d, 6m" — despite the docs
    implying it was optional); `7d` is used as the widest window short of
    `6m`, to keep results fresh without risking 0 matches. `offset` is
    still deliberately NOT sent — nothing has indicated it's required.

    Graceful by design, per your explicit ask: missing RAPIDAPI_KEY, a
    403/404/401/429 (auth/quota/not-found), a network error, an empty
    result set, or any other failure to assemble a live result set all
    degrade to the local mock_jobs.json fixture rather than raising or
    502'ing. Watch the terminal logs (WARNING/ERROR lines) to tell "no live
    results" apart from "your key/quota is actually broken."
    """

    def __init__(self, api_key: Optional[str] = None, location: str = JOBS_LOCATION):
        self._api_key = api_key or RAPIDAPI_KEY
        if not self._api_key:
            logger.warning(
                "ScraperAgent: RAPIDAPI_KEY is not set — every search will serve "
                "%s instead of live LinkedIn results.", MOCK_JOBS_PATH.name,
            )
        self._default_location = location  # e.g. "Israel" — passed straight through, no geoId needed

    def _headers(self) -> dict:
        return {"x-rapidapi-key": self._api_key, "x-rapidapi-host": LINKEDIN_JOB_SEARCH_API_HOST}

    def search(self, query: str, location: Optional[str] = None, num_results: int = 10) -> list[Job]:
        """Search the LinkedIn Job Search API for `query` and return up to `num_results` Job objects."""
        location_text = location or self._default_location

        if not self._api_key:
            return self._load_mock_jobs()

        params = {
            "title": query,
            "location": location_text,
            # Without this, description text is omitted from the response
            # entirely — not an optional nicety, this is what
            # RequirementsExtractorAgent needs to have anything to extract from.
            "description_format": "text",
            "limit": num_results,
            # Turns out required server-side (confirmed by a live 400:
            # "Missing or invalid 'time_frame' parameter. Must be one of:
            # 1h, 24h, 7d, 6m") despite the docs implying it was optional.
            # 7d is the widest window that isn't 6m, to keep results fresh
            # without being so narrow we risk 0 matches.
            "time_frame": "7d",
            # Still deliberately no `offset` — not part of the confirmed
            # param set for this endpoint.
        }

        try:
            response = requests.get(
                f"{LINKEDIN_JOB_SEARCH_API_BASE}/active-jb",
                headers=self._headers(),
                params=params,
                timeout=30,
            )
        except requests.exceptions.RequestException as exc:
            # DNS failure, timeout, connection refused, etc.
            logger.warning("ScraperAgent: network error calling LinkedIn Job Search API, falling back to %s: %s",
                            MOCK_JOBS_PATH.name, exc)
            return self._load_mock_jobs()

        if response.status_code in (401, 403, 404, 429):
            logger.warning(
                "ScraperAgent: LinkedIn Job Search API returned HTTP %s (auth/quota/not-found) — falling back "
                "to %s. If this keeps happening, check your RapidAPI subscription/plan limits or the endpoint path.",
                response.status_code, MOCK_JOBS_PATH.name,
            )
            return self._load_mock_jobs()
        if response.status_code != 200:
            # Covers the API's own documented 400/504 plus anything else
            # unexpected — same broad "don't 502 the user" fallback as Phase 11.
            logger.error("ScraperAgent: LinkedIn Job Search API returned HTTP %s: %s — falling back to %s",
                          response.status_code, response.text[:500], MOCK_JOBS_PATH.name)
            return self._load_mock_jobs()

        try:
            raw_jobs = response.json()
        except ValueError as exc:
            logger.error("ScraperAgent: could not parse LinkedIn Job Search API response as JSON: %s — falling back to %s",
                          exc, MOCK_JOBS_PATH.name)
            return self._load_mock_jobs()

        # This API's success response is a bare JSON array (no {success, data}
        # envelope like Phase 11's provider) — confirmed via the v1 docs'
        # response schema, with no envelope change mentioned for the legacy surface.
        if not isinstance(raw_jobs, list):
            logger.error("ScraperAgent: expected a JSON array from LinkedIn Job Search API, got %s — falling back to %s",
                          type(raw_jobs).__name__, MOCK_JOBS_PATH.name)
            return self._load_mock_jobs()

        raw_jobs = raw_jobs[:num_results]
        if not raw_jobs:
            logger.info(
                "ScraperAgent: 0 live results for %r in %r — falling back to %s",
                query, location_text, MOCK_JOBS_PATH.name,
            )
            return self._load_mock_jobs()

        logger.info("ScraperAgent: got %d raw results from LinkedIn Job Search API", len(raw_jobs))
        jobs: list[Job] = []
        for raw in raw_jobs:
            try:
                jobs.append(self._to_job(raw, query))
            except Exception as exc:
                logger.error("ScraperAgent: failed to map job %r, skipping: %s", raw.get("id"), exc)

        return jobs or self._load_mock_jobs()

    @staticmethod
    def _load_mock_jobs() -> list[Job]:
        """
        Load the fallback fixture (mock_jobs.json next to this file) and
        validate each entry through the shared Job schema, so a hand-edited
        fixture can never push malformed data into the frontend.

        Failure-safe by design: a missing/corrupt file degrades to an empty
        list + a loud log, never a crash.
        """
        try:
            raw = json.loads(MOCK_JOBS_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.error("ScraperAgent: fallback fixture missing at %s", MOCK_JOBS_PATH)
            return []
        except (OSError, ValueError) as exc:
            logger.error("ScraperAgent: could not read fallback fixture: %s", exc)
            return []

        if not isinstance(raw, list):
            logger.error("ScraperAgent: %s must contain a JSON array", MOCK_JOBS_PATH.name)
            return []

        jobs: list[Job] = []
        for i, item in enumerate(raw):
            try:
                jobs.append(Job.model_validate(item))
            except ValidationError as exc:
                # Skip the bad entry but keep the rest — one typo in the
                # fixture shouldn't blank the whole demo.
                logger.error("ScraperAgent: mock job #%d is invalid, skipping: %s", i, exc)

        logger.info("ScraperAgent: serving %d mock jobs from %s", len(jobs), MOCK_JOBS_PATH.name)
        return jobs

    def _to_job(self, raw: dict, query: str) -> Job:
        """
        Map one LinkedIn Job Search API result into our Job schema. Field
        names here are this provider's LEGACY (pre-v1) names, per
        Fantastic.Jobs' own "old to new" field-migration table:
          id (string) -> unchanged in v1
          organization (plain string, not nested like Phase 11's company.name)
          url, organization_url
          description_text (present because we pass description_format=text)
          directapply (renamed direct_apply only in v1 — this API still uses the old name)
          locations_derived (array of human-readable strings, e.g. ["Tel Aviv, Israel"])
        """
        job_id = str(raw.get("id") or uuid.uuid4())
        company_name = raw.get("organization") or "Unknown Company"
        color_index = int(hashlib.md5(company_name.encode()).hexdigest(), 16) % len(_AVATAR_PALETTE)

        locations_derived = raw.get("locations_derived") or []
        location_text = ", ".join(locations_derived) if locations_derived else ""

        description = raw.get("description_text") or ""

        return Job(
            id=job_id,
            co=company_name,
            loc=location_text,
            role=raw.get("title") or "",
            # A real skills list still needs RequirementsExtractorAgent to read
            # the description; the search query is the only tag we can trust here.
            tags=[query.strip().title()] if query.strip() else [],
            match=75,  # placeholder — real per-candidate scoring happens via CVMatcherAgent
            src="LinkedIn",
            url=raw.get("url") or "",
            direct=bool(raw.get("directapply")),
            color=_AVATAR_PALETTE[color_index],
            requirements={"raw_description": description} if description else {},
        )
