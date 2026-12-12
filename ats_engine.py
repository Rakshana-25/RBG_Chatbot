import io
import json
import logging
import os
import re

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader

load_dotenv()

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ATS_LLM_MODEL = "gemini-3.5-flash-lite"
ATS_PASSING_THRESHOLD = 70.0

_embedder: HuggingFaceEmbeddings | None = None


def get_embedder() -> HuggingFaceEmbeddings:
    """Initialize and cache the local sentence-transformer embedding model."""
    global _embedder
    if _embedder is None:
        _embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embedder


def load_jobs(jobs_path: str = "jobs.json") -> list[dict]:
    """Load open job descriptions from the local JSON store."""
    with open(jobs_path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract clean plain text from an uploaded PDF resume."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text.strip())
    return "\n\n".join(pages_text).strip()


def compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    """Compute normalized cosine similarity (0 to 100) between resume and job description."""
    embedder = get_embedder()
    vectors = embedder.embed_documents([resume_text[:4000], jd_text[:4000]])
    v1 = np.array(vectors[0], dtype=float)
    v2 = np.array(vectors[1], dtype=float)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    cosine_sim = float(np.dot(v1, v2) / denom)
    normalized = ((cosine_sim - 0.20) / 0.65) * 100.0
    return round(max(0.0, min(100.0, normalized)), 2)


def evaluate_resume_ats(resume_text: str, job: dict) -> dict:
    """Evaluate a PDF resume against a target job description for internal screening."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is missing in the environment configuration.")

    jd_full_text = (
        f"Role: {job['title']} ({job['department']})\n"
        f"Experience Required: {job['experience']}\n"
        f"Required Skills: {', '.join(job['required_skills'])}\n"
        f"Job Description: {job['description']}"
    )

    semantic_score = compute_semantic_similarity(resume_text, jd_full_text)

    client = genai.Client(api_key=api_key)
    prompt = f"""
You are a Technical Applicant Tracking System (ATS) evaluator for RBG.AI.
Evaluate the candidate's resume objectively against the target Job Description.

Target Job Description:
{jd_full_text}

Candidate Resume Text:
{resume_text[:8000]}

Return ONLY valid JSON with these exact keys:
- "llm_score": integer from 0 to 100 based on skill alignment, project relevance, and experience fit
- "matched_skills": list of strings (skills from the JD found in the resume)
- "missing_skills": list of strings (important skills from the JD missing in the resume)
"""

    response = client.models.generate_content(
        model=ATS_LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    raw_json = (response.text or "{}").strip()
    raw_json = re.sub(r"^```json\s*|\s*```$", "", raw_json).strip()
    parsed = json.loads(raw_json)

    llm_score = float(parsed.get("llm_score", 0))
    final_score = round((0.70 * llm_score) + (0.30 * semantic_score), 1)
    is_shortlisted = final_score >= ATS_PASSING_THRESHOLD

    logger.info(
        "Internal ATS Evaluation | Role: %s | Score: %.1f | Shortlisted: %s",
        job["title"],
        final_score,
        is_shortlisted,
    )

    return {
        "is_shortlisted": is_shortlisted,
        "ats_score": final_score,
        "matched_skills": parsed.get("matched_skills", []),
        "missing_skills": parsed.get("missing_skills", []),
    }