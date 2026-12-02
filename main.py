"""
JobPilot — Multi-Agent CV Tailor & Job Hunter
=============================================
Phase 1: Backend Foundation & API Wiring.

Architecture note (for Phase 2):
    /api/scan_jobs   ->  will be backed by the Scraper agent (CrewAI + SerpApi)
    /api/tailor_cv   ->  will be backed by the Tailor + Critic agent pipeline

For now, both endpoints return deterministic mock data that exactly mirrors
the data contracts the frontend consumes. When the CrewAI crews land, only
the service-layer functions (`get_jobs`, `tailor_cv_for_job`) change —
the routes and the frontend stay untouched.

Run:
    pip install fastapi "uvicorn[standard]"
    uvicorn main:app --reload --port 8000
"""

import io
import logging
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    # Used to recognize Gemini's 429 RESOURCE_EXHAUSTED specifically (see
    # _is_rate_limit_error below). Guarded because this is a "nice to have
    # precise check" — the string-matching fallback in _is_rate_limit_error
    # still works even if this import ever fails on some SDK version.
    from google.genai import errors as genai_errors
except ImportError:  # pragma: no cover - defensive; ships alongside google-genai
    genai_errors = None

from agents import (
    CriticAgent,
    CriticReview,
    CVMatcherAgent,
    CVMatchResult,
    CVTailorAgent,
    RequirementsExtractorAgent,
    ScraperAgent,
    TailoredCVOutput,
)
from schemas import Job

# So you can actually see what's failing in the terminal running uvicorn —
# without this, only WARNING+ messages show by default, and without the
# format string they're much harder to scan.
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------
# App setup
# --------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"  # place the provided HTML next to main.py

app = FastAPI(
    title="JobPilot API",
    version="0.1.0",
    description="Phase 1 foundation for the Multi-Agent CV Tailor & Job Hunter MVP.",
)

# Single shared instances — safe to reuse across requests.
_cv_matcher = CVMatcherAgent()
_cv_tailor = CVTailorAgent()
_critic = CriticAgent()
_scraper = ScraperAgent()
_requirements_extractor = RequirementsExtractorAgent()

# --------------------------------------------------------------------------
# Candidate profile store (Phase 3: in-memory, single-user demo scope).
# Phase 4: swap for a per-session/user-backed store (DB or signed cookie)
# once there's real auth — every agent below should keep reading through
# this same accessor so that swap doesn't ripple through the codebase.
# --------------------------------------------------------------------------
_candidate_profile: Optional["CandidateProfile"] = None

# --------------------------------------------------------------------------
# Last-scan cache (Phase 5: in-memory, single-user demo scope, same
# rationale as the profile store above).
#
# Jobs no longer live in a fixed array — they come from a live search.
# /api/tailor_cv needs to look up the EXACT job the user clicked "View CV"
# on, so we remember the last batch /api/scan_jobs returned instead of
# re-scraping (which would cost an extra API call and might not even
# return the same listing twice).
# --------------------------------------------------------------------------
_last_scan_results: list[Job] = []

# --------------------------------------------------------------------------
# Tailor/match cache (Phase 8: in-memory, single-user demo scope).
#
# tailor_cv_for_job() runs the full Extractor -> Matcher -> Tailor pipeline,
# which is 2-3 Gemini calls and several seconds. Once a job has been opened
# once in a session, re-opening it should be instant — keyed by job_id.
#
# Invalidation: every entry here is only valid for the CV text it was
# computed against. If the candidate profile changes (new upload, edited
# intake answers), ALL cached entries are stale — see _invalidate_tailor_cache(),
# called from both /api/profile and /api/upload_cv. The requirements-extraction
# cache on Job.requirements (see _get_structured_requirements) is untouched by
# this, since it depends only on the job description, not the candidate's CV.
# --------------------------------------------------------------------------
_tailor_cache: dict[str, "TailorResponse"] = {}


def _invalidate_tailor_cache(reason: str) -> None:
    if _tailor_cache:
        logger.info("Invalidating tailor/match cache (%d entries) — %s", len(_tailor_cache), reason)
    _tailor_cache.clear()


# --------------------------------------------------------------------------
# Gemini free-tier rate-limit resilience (Phase 10).
#
# The 4-agent pipeline (Extractor -> Matcher -> Tailor -> Critic) can trip
# the free tier's requests-per-minute cap even with the inter-call pauses in
# tailor_cv_for_job. A 429 here is expected/recoverable, not a bug — the
# fix is to wait out Gemini's own penalty window and retry, not to fail the
# request. Bounded at _MAX_RATE_LIMIT_RETRIES so a genuinely exhausted DAILY
# quota (which no amount of waiting fixes) can't hang a request forever.
# --------------------------------------------------------------------------

_MAX_RATE_LIMIT_RETRIES = 3
_RATE_LIMIT_COOLDOWN_SECONDS = 60


def _is_rate_limit_error(exc: Exception) -> bool:
    """
    True if `exc` is Gemini's 429 RESOURCE_EXHAUSTED.

    Prefers the SDK's structured error type (google.genai.errors.ClientError,
    code 429) when available, but falls back to string-matching the error
    text — error attribute shapes have shifted across google-genai SDK
    versions, and a resilience feature that silently stops working on a
    minor SDK bump defeats its own purpose.
    """
    if genai_errors is not None and isinstance(exc, genai_errors.ClientError):
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code == 429:
            return True
    text = str(exc)
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _call_with_rate_limit_retry(fn, *args, label: str, **kwargs):
    """
    Run one Gemini-backed agent call (fn(*args, **kwargs)). If it hits the
    free-tier rate limit, log a warning, sleep out the penalty window, and
    retry — up to _MAX_RATE_LIMIT_RETRIES attempts total. Any OTHER
    exception (schema mismatch, network error, ...) is not this helper's
    business: it's re-raised immediately for the caller's own error
    handling (e.g. _get_structured_requirements' and CriticAgent's
    degrade-gracefully paths in tailor_cv_for_job).

    `label` is just for the log line (e.g. "CVMatcherAgent") so a 429 in the
    terminal points straight at which agent tripped it.
    """
    for attempt in range(1, _MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                raise
            if attempt == _MAX_RATE_LIMIT_RETRIES:
                logger.error(
                    "%s: still rate-limited after %d attempts — giving up: %s",
                    label, attempt, exc,
                )
                raise
            logger.warning(
                "%s: hit Gemini 429 RESOURCE_EXHAUSTED (attempt %d/%d) — "
                "sleeping %ds for the free-tier penalty bucket to clear before retrying",
                label, attempt, _MAX_RATE_LIMIT_RETRIES, _RATE_LIMIT_COOLDOWN_SECONDS,
            )
            time.sleep(_RATE_LIMIT_COOLDOWN_SECONDS)


# --------------------------------------------------------------------------
# Data contracts (Pydantic models)
# These mirror the exact structures the frontend renders.
# --------------------------------------------------------------------------


class TailorRequest(BaseModel):
    jobId: str


class MatchCVRequest(BaseModel):
    cv_text: str = Field(..., description="Candidate's CV as raw text")
    job_requirements: dict = Field(..., description="Parsed job requirements JSON")


class ManualJobRequest(BaseModel):
    text: str = Field(..., description="Raw job description pasted by the candidate, e.g. copied from LinkedIn")


class CandidateProfile(BaseModel):
    """Captured from the frontend intake chat, and/or an uploaded CV file.

    raw_cv_text (Phase 7): full text extracted from an uploaded PDF/DOCX.
    When present it becomes the ground truth for every downstream agent —
    it's far richer than the synthesized intake summary."""

    name: str
    education: str
    experience: str
    stack: list[str] = Field(default_factory=list)
    project: str = ""
    raw_cv_text: str = ""

    def to_cv_text(self) -> str:
        """CV text block the matcher/tailor agents consume.

        Prefers the uploaded CV's extracted text; falls back to synthesizing
        from the intake answers. Downstream agents never know the difference."""
        if self.raw_cv_text.strip():
            return self.raw_cv_text
        stack_line = ", ".join(self.stack) if self.stack else "no listed technologies"
        return (
            f"{self.name} — Software Developer\n"
            f"Education: {self.education}\n"
            f"Experience level: {self.experience}\n"
            f"Technical stack: {stack_line}\n"
            f"Notable project: {self.project or 'N/A'}\n"
        )


class TailorResponse(BaseModel):
    cv: TailoredCVOutput
    match: CVMatchResult
    critic_review: Optional[CriticReview] = None


# --------------------------------------------------------------------------
# Search defaults + mock data still used as CVMatcherAgent/CVTailorAgent
# fallbacks when no candidate profile has been submitted yet.
# (Job listings themselves are no longer mocked — see ScraperAgent below.)
# --------------------------------------------------------------------------

DEFAULT_SEARCH_QUERY = "Junior Software Developer"

MOCK_JOB_REQUIREMENTS: dict = {
    "role": "Backend / Full-Stack Developer",
    "seniority": "Junior",
    "required_skills": ["Python", "REST API design", "SQL", "Git"],
    "preferred_skills": ["Docker", "AWS", "React", "CI/CD"],
    "required_experience": [
        "Building and consuming REST APIs",
        "Working with a relational database (SQL)",
        "Collaborative development using Git/version control",
    ],
    "education": "B.Sc. in Computer Science or equivalent practical experience",
}

MOCK_CV_TEXT: str = """
Ben Cohen — Software Developer
Tel Aviv, Israel | ben.cohen@email.com | github.com/bencohen

Education
B.Sc. in Computer Science, The Open University (2022–2025)

Projects
- TaskMate: Android task-management application built with Java and Firebase
  (Firestore for data, Firebase Auth for login). Implemented offline sync
  and push notifications.
- Personal portfolio website (HTML/CSS/JavaScript).

Skills
Java, Android SDK, Firebase, Git, basic Python, OOP fundamentals.
""".strip()


def get_jobs(query: Optional[str] = None) -> list[Job]:
    """Service layer — Phase 5: live results from ScraperAgent (JSearch via RapidAPI)."""
    return _scraper.search(query or DEFAULT_SEARCH_QUERY)


def _get_structured_requirements(job: Job) -> dict:
    """
    Phase 6: lazy extraction — ensure this job has STRUCTURED requirements
    before the matcher runs.

    ScraperAgent stores only {'raw_description': ...}. The first time a
    specific job is opened, RequirementsExtractorAgent turns that text into
    the structured shape CVMatcherAgent's prompt is written for
    (required_skills, preferred_skills, ...). The result is cached back onto
    the Job object (which lives in _last_scan_results), so re-opening the
    same job never pays for a second Gemini call.

    Degrades gracefully: extraction failure falls back to the raw-text dict
    (the old behavior) instead of failing the whole tailor request; a job
    with no description at all falls back to the demo requirements.
    """
    requirements = job.requirements or {}

    # Already extracted on a previous click — serve the cached version.
    if "required_skills" in requirements:
        return {k: v for k, v in requirements.items() if k != "raw_description"}

    raw_description = str(requirements.get("raw_description") or "")
    if not raw_description.strip():
        return MOCK_JOB_REQUIREMENTS

    try:
        extracted = _call_with_rate_limit_retry(
            _requirements_extractor.extract, raw_description, label="RequirementsExtractor"
        ).model_dump()
    except Exception as exc:
        # Extraction is an enhancement, not a gate — the matcher's prompt can
        # still work against raw text, so degrade rather than 500. Note this
        # also catches a rate-limit error that survived all its retries —
        # that's fine, the raw-text fallback still lets the pipeline proceed.
        logger.error("RequirementsExtractor failed for job %s: %s", job.id, exc, exc_info=True)
        return requirements

    extracted["role"] = job.role  # anchor the matcher's prompt to the actual role
    logger.info(
        "RequirementsExtractor: job %s -> %d required / %d preferred skills, seniority=%s",
        job.id,
        len(extracted.get("required_skills", [])),
        len(extracted.get("preferred_skills", [])),
        extracted.get("seniority_level"),
    )

    # Cache on the job itself; keep raw_description alongside for debugging
    # and any future UI that wants to show the original text.
    job.requirements = {**requirements, **extracted}

    # Throttle (Phase 9, bumped in Phase 10): the Gemini free tier's
    # requests-per-minute cap turned out stricter than 3s of headroom could
    # cover, so this pauses 8s. Only pause here when we actually just made a
    # live call — a cached job (the `if "required_skills" in requirements`
    # branch above) returns before ever reaching this line, so re-opening an
    # already-seen job stays instant.
    time.sleep(8)
    return extracted


def tailor_cv_for_job(job: Job, profile: Optional[CandidateProfile] = None) -> TailorResponse:
    """
    Service layer — Phase 6: the full Extractor -> Matcher -> Tailor pipeline.

    1. Build ground-truth CV text from the candidate's real intake profile
       (falls back to a demo CV if the intake chat hasn't run yet).
    2. RequirementsExtractorAgent (lazy, cached) turns the job's raw
       description into structured requirements.
    3. CVMatcherAgent scores the CV against those STRUCTURED requirements and
       returns concrete gaps/recommendations.
    4. CVTailorAgent takes that match report as its editing brief and
       rewrites the CV (bilingual Markdown) to address it — without
       inventing anything not present in the ground-truth text.
    5. CriticAgent does a final QA pass on the tailored CV — readability,
       professional tone, awkward AI phrasing — independent of whether the
       candidate is actually qualified (that's step 3's job).

    CriticAgent is a nice-to-have polish check, not a gate: if it fails
    (flaky Gemini call, schema mismatch, or a rate-limit that survived all
    its retries) the candidate still gets their tailored CV, just without a
    critic_review attached.

    Every live Gemini call below goes through _call_with_rate_limit_retry —
    a 429 mid-pipeline is retried with a cooldown instead of blowing up the
    request. Matcher and Tailor have no fallback content (unlike Extractor
    and Critic), so if either one exhausts its retries the exception is
    allowed to propagate — /api/tailor_cv turns it into a clean 503, not a
    raw crash.
    """
    cv_text = profile.to_cv_text() if profile else MOCK_CV_TEXT
    requirements = _get_structured_requirements(job)  # may itself pause 8s — see its own throttle note

    match = _call_with_rate_limit_retry(
        _cv_matcher.evaluate, cv_text, requirements, label="CVMatcherAgent"
    )
    time.sleep(8)  # throttle before Tailor — see Phase 9/10 note in _get_structured_requirements
    tailored = _call_with_rate_limit_retry(
        _cv_tailor.tailor, cv_text, job.co, job.role, requirements, match, label="CVTailorAgent"
    )
    time.sleep(8)  # throttle before Critic

    try:
        critic_review = _call_with_rate_limit_retry(
            _critic.review, tailored, requirements, label="CriticAgent"
        )
    except Exception as exc:
        logger.error("CriticAgent failed for job %s: %s", job.id, exc, exc_info=True)
        critic_review = None

    return TailorResponse(cv=tailored, match=match, critic_review=critic_review)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the SPA shell."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="index.html not found next to main.py")
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/api/scan_jobs", response_model=list[Job])
async def scan_jobs(q: Optional[str] = None) -> list[Job]:
    """
    Run a live search via ScraperAgent and return the results.
    `q` is the search term typed into the frontend searchbar; it's sent
    straight to JSearch, not used for local filtering anymore.
    """
    global _last_scan_results
    try:
        jobs = get_jobs(q)
    except Exception as exc:
        # This is the line to watch in your terminal: it prints the REAL reason
        # (bad key, out of searches, network issue, ...), not just "502".
        logger.error("scan_jobs failed for q=%r: %s", q, exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to fetch live job listings: {exc}")

    _last_scan_results = jobs  # remembered so /api/tailor_cv can find this exact job later
    return jobs


# Fixed accent color for manually-pasted jobs — visually distinguishes them
# from ScraperAgent results in the job list without needing a hash/palette
# lookup (there's no company name to hash yet; that only shows up once
# RequirementsExtractorAgent — or a human — reads the pasted text).
_MANUAL_JOB_COLOR = "#ffd08a"


@app.post("/api/manual_job", response_model=Job)
async def manual_job(req: ManualJobRequest) -> Job:
    """
    Manual Job Ingestion: lets the candidate paste a job description directly
    (e.g. copied from LinkedIn) instead of waiting on ScraperAgent/JSearch —
    useful whenever JSearch has no coverage for a specific posting, or the
    candidate found it somewhere JSearch doesn't index at all.

    Deliberately does NOT call an LLM here (same philosophy as ScraperAgent):
    this route just structures the raw text into our shared Job shape with
    `requirements={'raw_description': text}`. RequirementsExtractorAgent
    still runs lazily on the first "View CV" click via
    _get_structured_requirements — a manually pasted job is, from that point
    on, indistinguishable from a scraped one.

    Appended straight into `_last_scan_results` (not replacing it) so
    /api/tailor_cv can find it later without disturbing whatever the last
    /api/scan_jobs search returned.
    """
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="הדביקו תיאור משרה לפני השליחה.")

    job_id = f"manual-{int(time.time())}"
    # Best-effort title guess from the first non-empty line — good enough to
    # render in the job list; the real structured requirements (and thus the
    # match/tailor quality) come from RequirementsExtractorAgent, not this line.
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    role = first_line[:120] if first_line else "משרה שהודבקה ידנית"

    job = Job(
        id=job_id,
        co="הודבק ידנית",
        loc="—",
        role=role,
        tags=[],
        match=75,  # placeholder — same convention as ScraperAgent, real score is per-candidate
        src="הדבקה ידנית",
        url="",
        direct=False,
        color=_MANUAL_JOB_COLOR,
        requirements={"raw_description": text},
    )

    _last_scan_results.append(job)
    logger.info("manual_job: added %s (%d chars of description)", job_id, len(text))
    return job


@app.post("/api/tailor_cv", response_model=TailorResponse)
async def tailor_cv(req: TailorRequest) -> TailorResponse:
    """
    Return a tailored CV (he + en) plus the CVMatcherAgent's report for the
    given job, built from whatever candidate profile is currently on file.
    Phase 4: cv construction becomes the Tailor -> Critic pipeline entry point.
    """
    job = next((j for j in _last_scan_results if j.id == req.jobId), None)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job {req.jobId} not found in the last scan — try scanning again.",
        )

    cached = _tailor_cache.get(req.jobId)
    if cached is not None:
        logger.info("tailor_cv: cache hit for job %s — no Gemini calls made", req.jobId)
        return cached

    try:
        result = tailor_cv_for_job(job, _candidate_profile)
    except Exception as exc:
        # Matcher/Tailor have no fallback content, so a rate-limit error that
        # survived _call_with_rate_limit_retry's retries (or any other
        # pipeline failure) lands here instead of Extractor/Critic's own
        # degrade-gracefully paths. Either way, the candidate gets a clear,
        # actionable response — never an unhandled 500 with a raw traceback.
        if _is_rate_limit_error(exc):
            logger.error(
                "tailor_cv: job %s still rate-limited after retries — see the "
                "warnings above for how many attempts were made", req.jobId,
            )
            raise HTTPException(
                status_code=503,
                detail="Gemini's free-tier rate limit is exhausted even after retrying. "
                "Please wait a minute and try again.",
            )
        logger.error("tailor_cv failed for job %s: %s", req.jobId, exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Failed to tailor CV: {exc}")

    _tailor_cache[req.jobId] = result
    return result


@app.post("/api/profile", response_model=CandidateProfile)
async def save_profile(profile: CandidateProfile) -> CandidateProfile:
    """
    Persist the candidate profile collected by the frontend intake chat.
    Every downstream agent (matcher, tailor) reads through the same
    `_candidate_profile` accessor, so swapping this for a real per-user
    store later (Phase 4) doesn't ripple through the rest of the app.
    """
    global _candidate_profile
    # Don't let the intake chat (which never sends raw_cv_text) silently wipe
    # a previously uploaded CV — carry it over unless the new payload has one.
    if _candidate_profile is not None and not profile.raw_cv_text:
        profile.raw_cv_text = _candidate_profile.raw_cv_text
    _candidate_profile = profile
    _invalidate_tailor_cache("candidate profile updated via intake")
    return profile


@app.get("/api/profile", response_model=Optional[CandidateProfile])
async def get_profile() -> Optional[CandidateProfile]:
    """Return the currently stored candidate profile, if any."""
    return _candidate_profile


@app.get("/api/get_profile_cv")
async def get_profile_cv() -> dict:
    """
    "View My CV": the candidate's BASE CV as Markdown, rendered from the
    stored intake profile. This is the untailored ground truth every
    per-job tailoring starts from — no LLM call, just formatting, so it's
    instant and always reflects exactly what's on file.
    """
    if _candidate_profile is None:
        raise HTTPException(
            status_code=404,
            detail="No candidate profile on file yet — complete the intake chat first.",
        )
    p = _candidate_profile
    if p.raw_cv_text.strip():
        # Uploaded CV: show the extracted text itself — that's the actual
        # ground truth the agents work from now.
        header = f"# {p.name}\n\n" if p.name else ""
        return {"name": p.name, "cv_markdown": header + p.raw_cv_text, "source": "upload"}
    stack_line = ", ".join(p.stack) if p.stack else "—"
    cv_markdown = (
        f"# {p.name}\n\n"
        f"## השכלה\n{p.education or '—'}\n\n"
        f"## ניסיון\n{p.experience or '—'}\n\n"
        f"## טכנולוגיות\n{stack_line}\n\n"
        f"## פרויקט בולט\n{p.project or '—'}\n"
    )
    return {"name": p.name, "cv_markdown": cv_markdown, "source": "intake"}


_MAX_CV_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB is plenty for any real CV


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="PDF support not installed on the server — run: pip install pypdf",
        ) from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        logger.error("upload_cv: PDF text extraction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=422, detail="Could not read this PDF — is it corrupted?") from exc


def _extract_docx_text(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="DOCX support not installed on the server — run: pip install python-docx",
        ) from exc
    try:
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as exc:
        logger.error("upload_cv: DOCX text extraction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=422, detail="Could not read this DOCX — is it corrupted?") from exc


@app.post("/api/upload_cv")
async def upload_cv(file: UploadFile = File(...)) -> dict:
    """
    Phase 7: "Upload Existing CV". Extracts the text and stores it on the
    candidate profile (raw_cv_text), so every downstream agent — Extractor,
    Matcher, Tailor — transparently works from the real CV instead of the
    synthesized intake summary. Creates a minimal profile if the intake chat
    hasn't run yet.
    """
    global _candidate_profile

    data = await file.read()
    if len(data) > _MAX_CV_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large — max 5 MB.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix == ".pdf":
        text = _extract_pdf_text(data)
    elif suffix == ".docx":
        text = _extract_docx_text(data)
    elif suffix == ".doc":
        raise HTTPException(
            status_code=415,
            detail="Legacy .doc isn't supported — please re-save the file as PDF or DOCX.",
        )
    else:
        raise HTTPException(status_code=415, detail="Unsupported file type — upload a PDF or DOCX.")

    text = text.strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted — the file may be a scanned image. "
            "Export a text-based PDF and try again.",
        )

    if _candidate_profile is None:
        _candidate_profile = CandidateProfile(
            name="", education="", experience="", raw_cv_text=text
        )
    else:
        _candidate_profile.raw_cv_text = text

    _invalidate_tailor_cache("new CV uploaded")
    logger.info("upload_cv: stored %d chars from %r", len(text), file.filename)
    return {"chars": len(text), "filename": file.filename}


@app.post("/api/match_cv", response_model=CVMatchResult)
async def match_cv(req: MatchCVRequest) -> CVMatchResult:
    """
    Score a candidate CV against parsed job requirements.
    Phase 2: this is the CV Matching Module's entry point.
    """
    return _cv_matcher.evaluate(req.cv_text, req.job_requirements)


@app.get("/api/health", include_in_schema=False)
async def health() -> dict:
    return {"status": "ok", "phase": 2}


# --------------------------------------------------------------------------
# Standalone demo: run Matcher -> Tailor end-to-end without a server.
#   python main.py
# --------------------------------------------------------------------------

if __name__ == "__main__":
    matcher = CVMatcherAgent()
    tailor = CVTailorAgent()

    match_result = matcher.evaluate(MOCK_CV_TEXT, MOCK_JOB_REQUIREMENTS)
    print("=== Match Report ===")
    print(match_result.model_dump_json(indent=2))

    tailored = tailor.tailor(
        MOCK_CV_TEXT,
        job_co="Acme Corp",
        job_role=MOCK_JOB_REQUIREMENTS["role"],
        job_requirements=MOCK_JOB_REQUIREMENTS,
        match_result=match_result,
    )
    print("\n=== Tailoring Notes ===")
    print(tailored.tailoring_notes)
    print("\n=== Tailored CV (EN) ===")
    print(tailored.en.markdown)
    print("\n=== Tailored CV (HE) ===")
    print(tailored.he.markdown)