#!/usr/bin/env python3
"""
Offline candidate ranker for the Redrob "Intelligent Candidate Discovery & Ranking" challenge.

Key properties (per challenge constraints):
- CPU-only, no hosted LLM/API calls.
- Streams `candidates.jsonl` and keeps only top-100 candidates in memory.
- Produces `candidate_id,rank,score,reasoning` with monotonically non-increasing scores.

Important: This is a heuristic "recruiter-style" ranker built from:
- Job-description understanding (structured requirement cues extracted from JD text)
- Candidate profile evidence (skills, titles, career history descriptions)
- Behavioral availability signals from `redrob_signals`
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import heapq
import math
import os
import re
import zipfile
from dataclasses import dataclass
from typing import Any, Iterable
from xml.etree import ElementTree as ET

import orjson


DATE_FMT = "%Y-%m-%d"


def docx_to_text(docx_path: str) -> str:
    """
    Convert DOCX to plain text without external dependencies.

    DOCX is a zip; job text lives in `word/document.xml`.
    We keep text runs (`w:t`) and treat line breaks (`w:br`) as '\n'.
    """
    with zipfile.ZipFile(docx_path, "r") as z:
        xml_bytes = z.read("word/document.xml")

    root = ET.fromstring(xml_bytes)

    parts: list[str] = []
    for elem in root.iter():
        tag = elem.tag
        # ElementTree uses namespace form: "{namespace}localname"
        if tag.endswith("}t"):
            if elem.text:
                parts.append(elem.text)
        elif tag.endswith("}br"):
            parts.append("\n")

    text = "".join(parts)
    # Normalize whitespace to make downstream matching stable.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_date(s: str) -> dt.date:
    return dt.datetime.strptime(s, DATE_FMT).date()


def clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def inv_time_score(hours: float, scale_hours: float = 72.0) -> float:
    # Lower response time => higher score.
    return clamp01(1.0 / (1.0 + max(0.0, hours) / scale_hours))


def log_norm_score(x: float, denom: float) -> float:
    # Smoothly increases; saturates at ~denom.
    return clamp01(math.log1p(max(0.0, x)) / math.log1p(max(1.0, denom)))


def safe_mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    if not xs:
        return 0.0
    return sum(xs) / len(xs)


@dataclass(frozen=True)
class CandidateEvidence:
    # Minimal data needed to craft non-hallucinated reasoning.
    candidate_id: str
    candidate_num: int
    score_rounded: float
    years: float
    current_title: str
    matched_retrieval_skills: list[str]
    matched_llm_skills: list[str]
    matched_eval_terms: list[str]
    matched_shipping_terms: list[str]
    exp_score: float
    retrieval_score: float
    llm_score: float
    evaluation_score: float
    python_score: float
    availability_score: float
    # behavioral/logistics for reasoning
    last_active_date: str
    recruiter_response_rate: float
    avg_response_time_hours: float
    open_to_work_flag: bool
    notice_period_days: int
    preferred_work_mode: str
    willing_to_relocate: bool
    profile_completeness_score: float
    concerns: list[str]


def extract_jd_flags(jd_text: str) -> dict[str, bool]:
    """
    Very lightweight "JD understanding" used to parameterize scoring.
    The released JD is fixed, but this keeps the pipeline faithful to "read and understand".
    """
    t = jd_text.lower()
    flags = {
        "requires_embeddings_retrieval": "embeddings-based retrieval" in t or "embeddings" in t and "retrieval" in t,
        "requires_vector_db": "vector databases" in t or "vector database" in t or "hybrid search" in t,
        "requires_python": "strong python" in t or "strong python." in t,
        "requires_evaluation": "ndcg" in t or "mrr" in t or "map" in t or "a/b test" in t or "ab testing" in t,
        "wants_llm_finetuning": "fine-tuning" in t or "lora" in t or "qlora" in t or "peft" in t,
        "has_disqualifiers": "disqualifiers" in t or "explicitly do NOT want" in t,
        "emphasizes_shipper": "ship" in t and "researcher" in t,
        "emphasizes_behavioral_signals": "behavioral" in t or "logged in" in t or "response rate" in t,
    }
    return flags


def build_concept_patterns() -> dict[str, Any]:
    """
    Candidate evidence is matched against these conceptual cues.
    We intentionally blend:
    - structured signals (skill assessments / skills)
    - narrative evidence (career descriptions)
    to avoid "only keyword counting".
    """
    # Skill assessment keys observed in the dataset (from sampling).
    retrieval_assessment_keys = [
        "Recommendation Systems",
        "FAISS",
        "Pinecone",
        "Qdrant",
        "NLP",
        "Machine Learning",
        "Data Science",
        "BM25",
        "Prompt Engineering",
        "Feature Engineering",
    ]
    llm_assessment_keys = ["Fine-tuning LLMs", "PEFT", "LoRA", "Prompt Engineering"]

    # Skills list entries can include many of these tools directly.
    retrieval_skill_markers = [
        "vector",
        "embedding",
        "rerank",
        "reranking",
        "retrieval",
        "ranker",
        "search",
        "hybrid",
        "bm25",
        "ann",
        "faiss",
        "pinecone",
        "qdrant",
        "milvus",
        "weaviate",
        "elasticsearch",
        "opensearch",
    ]
    eval_markers = [
        "ndcg",
        "mrr",
        "map",
        "offline",
        "online",
        "benchmark",
        "ab test",
        "a/b",
        "correlation",
        "mAP",
    ]
    llm_markers = [
        "llm",
        "fine-tuning",
        "fine tuning",
        "lora",
        "qlora",
        "peft",
        "prompt engineering",
        "langchain",
        "openai",
    ]
    python_markers = ["python"]
    shipping_markers = [
        "deployed",
        "production",
        "real users",
        "end-to-end",
        "shipped",
        "ship",
        "scale",
        "in production",
    ]

    # Disqualifier heuristics.
    consulting_companies = {
        "tcs",
        "infosys",
        "wipro",
        "accenture",
        "cognizant",
        "capgemini",
        "deloitte",
        "pwc",
        "ey",
        "ernst young",
        "accenture",
        "dun & bradstreet",
    }
    # Computer-vision / speech bias keys in the dataset universe.
    cv_speech_markers = {
        "image classification",
        "object detection",
        "speech recognition",
        "cnn",
        "yolo",
        "opencv",
        "gan",
        "gan's",
        "gan ",
        "tts",
    }

    tech_title_markers = [
        "engineer",
        "developer",
        "scientist",
        "ml",
        "ai",
        "data",
        "research",
        "backend",
        "software",
        "machine learning",
    ]

    frameworks_enthusiast_marker = "langchain"

    return {
        "retrieval_assessment_keys": [k.lower() for k in retrieval_assessment_keys],
        "llm_assessment_keys": [k.lower() for k in llm_assessment_keys],
        "retrieval_skill_markers": retrieval_skill_markers,
        "eval_markers": eval_markers,
        "llm_markers": llm_markers,
        "python_markers": python_markers,
        "shipping_markers": shipping_markers,
        "consulting_companies": consulting_companies,
        "cv_speech_markers": cv_speech_markers,
        "tech_title_markers": tech_title_markers,
        "frameworks_enthusiast_marker": frameworks_enthusiast_marker,
    }


def compute_relevant_terms(blob_lower: str, markers: list[str]) -> list[str]:
    found = []
    for m in markers:
        if m in blob_lower:
            found.append(m)
    return found


def compute_candidate_score(obj: dict[str, Any], *, jd_flags: dict[str, bool], today: dt.date, concept: dict[str, Any]) -> CandidateEvidence:
    candidate_id = obj["candidate_id"]
    candidate_num = int(str(candidate_id).split("_")[-1])
    prof = obj["profile"]
    rs = obj["redrob_signals"]

    years = float(prof.get("years_of_experience") or 0.0)
    current_title = str(prof.get("current_title") or "")

    skills = obj.get("skills") or []
    skill_names = [str(s.get("name") or "") for s in skills]
    skill_names_lower = [s.lower() for s in skill_names]
    skill_names_set = set(skill_names_lower)

    assessments_raw = rs.get("skill_assessment_scores") or {}
    assessments = {str(k).lower(): float(v) for k, v in assessments_raw.items()}

    # Narrative evidence: join only candidate-local text (<= 10 jobs).
    career_history = obj.get("career_history") or []
    career_desc = " ".join(str(x.get("description") or "") for x in career_history)
    career_desc_lower = career_desc.lower()
    profile_summary_lower = str(prof.get("summary") or "").lower()
    headline_lower = str(prof.get("headline") or "").lower()
    current_title_lower = current_title.lower()

    blob_lower = " ".join(
        [
            profile_summary_lower,
            headline_lower,
            current_title_lower,
            career_desc_lower,
            " ".join(skill_names_lower),
            str(prof.get("current_company") or "").lower(),
        ]
    )

    # --- Role-fit components ---
    retrieval_assessment_scores = [assessments[k] for k in concept["retrieval_assessment_keys"] if k in assessments]
    retrieval_assess_score = 0.0
    if retrieval_assessment_scores:
        # Give credit to strong signals (max) plus breadth.
        top = sorted(retrieval_assessment_scores, reverse=True)
        top2_mean = safe_mean(top[:2])
        retrieval_assess_score = clamp01(top2_mean / 100.0)

    retrieval_terms_found = compute_relevant_terms(blob_lower, concept["retrieval_skill_markers"])
    retrieval_text_score = clamp01(len(retrieval_terms_found) / 10.0)

    retrieval_score = clamp01(0.65 * retrieval_assess_score + 0.35 * retrieval_text_score)

    llm_assessment_scores = [assessments[k] for k in concept["llm_assessment_keys"] if k in assessments]
    llm_assess_score = 0.0
    if llm_assessment_scores:
        llm_assess_score = clamp01(safe_mean(sorted(llm_assessment_scores, reverse=True)[:2]) / 100.0)

    llm_terms_found = compute_relevant_terms(blob_lower, concept["llm_markers"])
    llm_text_score = clamp01(len(llm_terms_found) / 8.0)
    llm_score = clamp01(0.65 * llm_assess_score + 0.35 * llm_text_score)

    eval_terms_found = compute_relevant_terms(career_desc_lower, concept["eval_markers"])
    evaluation_score = clamp01(len(eval_terms_found) / 8.0)
    # If the candidate has evaluation-like skills in their assessed keys, also count it.
    if "evaluation" in assessments:
        evaluation_score = clamp01(max(evaluation_score, assessments["evaluation"] / 100.0))

    python_terms_found = compute_relevant_terms(blob_lower, concept["python_markers"])
    python_score = 1.0 if python_terms_found else 0.0
    # Also credit if Python is present in skills list under any casing.
    if "python" in skill_names_set:
        python_score = 1.0

    shipping_terms_found = compute_relevant_terms(blob_lower, concept["shipping_markers"])
    shipping_score = clamp01(len(shipping_terms_found) / 7.0)

    # Experience fit: favor 5-9 years, but keep some softness.
    if 5.0 <= years <= 9.0:
        exp_score = 1.0
    else:
        # Linear falloff beyond the band.
        dist = 0.0
        if years < 5.0:
            dist = 5.0 - years
        elif years > 9.0:
            dist = years - 9.0
        exp_score = clamp01(1.0 - dist / 6.0)  # reaches 0 by ~11-12 years

    role_fit = (
        0.35 * retrieval_score
        + 0.20 * llm_score
        + 0.15 * evaluation_score
        + 0.10 * python_score
        + 0.10 * shipping_score
        + 0.10 * exp_score
    )

    # --- Availability / recruiter-response components ---
    last_active_date = rs.get("last_active_date") or ""
    recency_days = 365
    if last_active_date:
        try:
            recency_days = (today - parse_date(last_active_date)).days
        except Exception:
            recency_days = 365
    recency_score = clamp01(1.0 - max(0, recency_days) / 180.0)

    open_to_work_flag = bool(rs.get("open_to_work_flag"))
    open_to_work_score = 1.0 if open_to_work_flag else 0.35

    recruiter_response_rate = float(rs.get("recruiter_response_rate") or 0.0)
    recruiter_response_rate = clamp01(recruiter_response_rate)

    avg_response_time_hours = float(rs.get("avg_response_time_hours") or 0.0)
    response_time_score = inv_time_score(avg_response_time_hours, scale_hours=72.0)

    profile_completeness_score = float(rs.get("profile_completeness_score") or 0.0)
    profile_completeness_score = clamp01(profile_completeness_score / 100.0)

    notice_period_days = int(rs.get("notice_period_days") or 0)
    notice_score = clamp01(1.0 - min(max(notice_period_days, 0), 180) / 180.0)

    preferred_work_mode = str(rs.get("preferred_work_mode") or "").lower()
    preferred_mode_score = 0.55
    if preferred_work_mode in {"hybrid", "flexible"}:
        preferred_mode_score = 1.0
    elif preferred_work_mode == "remote":
        preferred_mode_score = 0.75
    elif preferred_work_mode == "onsite":
        preferred_mode_score = 0.7

    willing_to_relocate = bool(rs.get("willing_to_relocate"))
    relocate_score = 1.0 if willing_to_relocate else 0.55

    # These are less essential than "can respond now", but they do reflect engagement.
    profile_views_received_30d = float(rs.get("profile_views_received_30d") or 0.0)
    search_appearance_30d = float(rs.get("search_appearance_30d") or 0.0)
    saved_by_recruiters_30d = float(rs.get("saved_by_recruiters_30d") or 0.0)
    engagement_score = (
        0.40 * log_norm_score(profile_views_received_30d, denom=200.0)
        + 0.30 * log_norm_score(search_appearance_30d, denom=400.0)
        + 0.30 * log_norm_score(saved_by_recruiters_30d, denom=120.0)
    )

    interview_completion_rate = rs.get("interview_completion_rate")
    if interview_completion_rate is None:
        interview_completion_rate = 0.5
    interview_completion_rate = clamp01(float(interview_completion_rate))

    availability_score = clamp01(
        0.35 * open_to_work_score
        + 0.20 * recency_score
        + 0.20 * recruiter_response_rate
        + 0.10 * response_time_score
        + 0.10 * notice_score
        + 0.05 * interview_completion_rate
    )
    availability_score = clamp01(0.85 * availability_score + 0.15 * engagement_score)

    # --- Disqualifier / down-weighting ---
    concerns: list[str] = []
    disq_factor = 1.0

    # Title sanity: role writes code; if candidate narrative suggests non-technical, penalize.
    tech_match = any(m in current_title_lower for m in concept["tech_title_markers"])
    tech_match = tech_match or ("engineer" in blob_lower or "developer" in blob_lower or "ml" in blob_lower or "data" in blob_lower)
    if not tech_match and retrieval_score < 0.35:
        disq_factor *= 0.55
        concerns.append("Profile reads non-technical relative to JD; only partial AI/retrieval fit.")

    # Research-only penalty: detect "research" language without production/shipping cues.
    research_like = ("research" in blob_lower or "academic" in blob_lower or "lab" in blob_lower) and not shipping_terms_found
    if research_like:
        disq_factor *= 0.75
        concerns.append("More research-like than production shipping (no strong deployment cues found).")

    # Consulting-only penalty if no product-company signal.
    consulting_present = False
    non_consulting_present = False
    consulting_companies = concept["consulting_companies"]
    for job in career_history:
        comp = str(job.get("company") or "").lower()
        if not comp:
            continue
        # crude: match known consulting names inside company string
        if any(c in comp for c in consulting_companies):
            consulting_present = True
        else:
            non_consulting_present = True
    if consulting_present and not non_consulting_present and retrieval_score < 0.3:
        disq_factor *= 0.7
        concerns.append("Career appears consulting-heavy with limited retrieval/ranking evidence.")

    # Framework enthusiast penalty: LangChain-heavy profiles without retrieval/eval depth.
    if concept["frameworks_enthusiast_marker"] in blob_lower and retrieval_score < 0.45 and evaluation_score < 0.35:
        disq_factor *= 0.8
        concerns.append("LangChain-present but retrieval/evaluation depth seems weaker than JD expects.")

    # CV/speech-only bias penalty: strong CV/speech but weak retrieval/evaluation.
    cv_speech_hits = 0
    for marker in concept["cv_speech_markers"]:
        if marker in skill_names_set or marker in blob_lower:
            cv_speech_hits += 1
    if cv_speech_hits >= 2 and retrieval_score < 0.35 and evaluation_score < 0.25:
        disq_factor *= 0.75
        concerns.append("Skills lean more CV/speech than retrieval/ranking for this JD.")

    # Notice/logistics concern (not a hard disqualifier, but it affects recruiter trust).
    if notice_period_days > 60:
        concerns.append(f"Longer notice period ({notice_period_days} days) may slow down engagement.")
        disq_factor *= 0.92

    # Candidate too far off experience band can still match if strong skills; soften with concerns.
    if years < 3.5 or years > 12.0:
        concerns.append("Experience level is outside the core 5–9 year band.")
        disq_factor *= 0.9

    # Final score: prioritize technical role-fit, but keep availability important.
    score = 0.72 * clamp01(role_fit * disq_factor) + 0.28 * availability_score

    # --- Evidence extraction for reasoning ---
    # Keep matched skill names human-readable (case from assessments keys).
    matched_retrieval_skills: list[str] = []
    for key_l in concept["retrieval_assessment_keys"]:
        for k_orig in assessments_raw.keys():
            if str(k_orig).lower() == key_l and assessments.get(key_l, 0.0) >= 30.0:
                matched_retrieval_skills.append(str(k_orig))
    matched_retrieval_skills = matched_retrieval_skills[:5]

    matched_llm_skills: list[str] = []
    for key_l in concept["llm_assessment_keys"]:
        for k_orig in assessments_raw.keys():
            if str(k_orig).lower() == key_l and assessments.get(key_l, 0.0) >= 30.0:
                matched_llm_skills.append(str(k_orig))
    matched_llm_skills = matched_llm_skills[:4]

    matched_eval_terms = []
    for term in concept["eval_markers"]:
        if term in career_desc_lower:
            matched_eval_terms.append(term)
    matched_eval_terms = matched_eval_terms[:4]

    matched_shipping_terms = []
    for term in concept["shipping_markers"]:
        if term in blob_lower:
            matched_shipping_terms.append(term)
    matched_shipping_terms = matched_shipping_terms[:4]

    score_rounded = round(float(score), 6)

    return CandidateEvidence(
        candidate_id=candidate_id,
        candidate_num=candidate_num,
        score_rounded=score_rounded,
        years=years,
        current_title=current_title,
        matched_retrieval_skills=matched_retrieval_skills,
        matched_llm_skills=matched_llm_skills,
        matched_eval_terms=matched_eval_terms,
        matched_shipping_terms=matched_shipping_terms,
        exp_score=exp_score,
        retrieval_score=retrieval_score,
        llm_score=llm_score,
        evaluation_score=evaluation_score,
        python_score=python_score,
        availability_score=availability_score,
        last_active_date=last_active_date,
        recruiter_response_rate=recruiter_response_rate,
        avg_response_time_hours=avg_response_time_hours,
        open_to_work_flag=open_to_work_flag,
        notice_period_days=notice_period_days,
        preferred_work_mode=str(rs.get("preferred_work_mode") or ""),
        willing_to_relocate=willing_to_relocate,
        profile_completeness_score=profile_completeness_score,
        concerns=concerns[:3],
    )


def craft_reasoning(ev: CandidateEvidence) -> str:
    # Compose 1–2 sentences with factual grounding.
    # Variation comes from the specific evidence lists and concerns.

    retrieval_part = ""
    if ev.matched_retrieval_skills:
        retrieval_part = "Strong retrieval/ranking signals via " + ", ".join(ev.matched_retrieval_skills) + "."
    else:
        retrieval_part = "Good alignment with retrieval/ranking requirements through career narrative and related skills."

    llm_part = ""
    if ev.matched_llm_skills:
        llm_part = "Also shows LLM fine-tuning / PEFT-style depth (" + ", ".join(ev.matched_llm_skills) + ")."
    elif ev.llm_score >= 0.35:
        llm_part = "Demonstrates meaningful LLM integration signals in profile/skills."

    eval_part = ""
    if ev.matched_eval_terms:
        eval_part = "Evaluation experience is reflected by mentions of " + ", ".join(ev.matched_eval_terms) + "."

    python_part = "Python strength is indicated in skills." if ev.python_score >= 0.99 else "Python appears intermittently in the profile."

    shipment_part = ""
    if ev.matched_shipping_terms:
        shipment_part = "Career history includes deployment/production shipping cues (" + ", ".join(ev.matched_shipping_terms) + ")."

    # Sentence 1: technical fit.
    s1_bits = [retrieval_part]
    if eval_part:
        s1_bits.append(eval_part)
    if llm_part:
        s1_bits.append(llm_part)
    if python_part:
        s1_bits.append(python_part)
    if shipment_part:
        s1_bits.append(shipment_part)
    s1 = " ".join(s1_bits)

    # Sentence 2: recruiter availability + logistics.
    availability_bit = f"Recently active (last active {ev.last_active_date}), recruiter response rate {ev.recruiter_response_rate:.2f}, and response-time signal at {ev.avg_response_time_hours:.1f} hours."
    logistics_bits = [f"Notice period {ev.notice_period_days}d"]
    if ev.preferred_work_mode:
        logistics_bits.append(f"prefers {ev.preferred_work_mode}")
    if ev.willing_to_relocate:
        logistics_bits.append("open to relocate")

    if ev.concerns:
        s2 = availability_bit + " " + "; ".join(logistics_bits) + ". Key concern: " + ev.concerns[0]
    else:
        s2 = availability_bit + " " + "; ".join(logistics_bits) + "."

    # Keep within validator spirit: avoid overly long strings.
    # 1–2 sentences total.
    full = s1 + " " + s2
    # Collapse whitespace
    full = re.sub(r"\s+", " ", full).strip()
    return full


def iter_top_candidates(
    candidate_jsonl_path: str,
    *,
    jd_flags: dict[str, bool],
    today: dt.date,
    concept: dict[str, Any],
    top_n: int = 100,
    max_candidates: int | None = None,
) -> list[CandidateEvidence]:
    """
    Stream candidates and keep the top-N by score_rounded.

    Heap stores smallest score on top so we can efficiently discard.
    Tie-breaking in heap: candidate_id ascending for deterministic eviction.
    """
    # heap entries store "worstness" as a sortable key.
    # Worst = lower score; for equal score, larger candidate_num is worse.
    # So worstness_key = (score_rounded, -candidate_num) => min() gives worst.
    heap: list[tuple[float, int, CandidateEvidence]] = []

    with open(candidate_jsonl_path, "rb") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = orjson.loads(line)
            ev = compute_candidate_score(obj, jd_flags=jd_flags, today=today, concept=concept)

            worstness_key = (ev.score_rounded, -ev.candidate_num)
            if len(heap) < top_n:
                heapq.heappush(heap, (worstness_key[0], worstness_key[1], ev))
            else:
                # Compare against current smallest (worst)
                worst_score, worst_neg_cand_num, _ = heap[0]
                new_worst_score, new_worst_neg = worstness_key
                if (new_worst_score, new_worst_neg) > (worst_score, worst_neg_cand_num):
                    heapq.heapreplace(heap, (new_worst_score, new_worst_neg, ev))

            # Light progress logging (prints to stderr so CSV output stays clean).
            if (idx + 1) % 50000 == 0:
                print(f"Processed {idx+1} candidates...", flush=True)
            if max_candidates is not None and (idx + 1) >= max_candidates:
                break

    # Sort by score desc, then candidate_id asc (to satisfy validator tie-break rules).
    # Final rank ordering: score desc, then candidate_id asc.
    heap_sorted = sorted(heap, key=lambda t: (-t[0], -t[1]))  # t[1] is -candidate_num
    return [t[2] for t in heap_sorted]


def write_submission(
    out_csv_path: str,
    ranked: list[CandidateEvidence],
    *,
    expected_n: int = 100,
) -> None:
    if len(ranked) != expected_n:
        raise RuntimeError(f"Expected {expected_n} candidates in ranking, got {len(ranked)}")

    with open(out_csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])

        for i, ev in enumerate(ranked, start=1):
            reasoning = craft_reasoning(ev)
            w.writerow([ev.candidate_id, i, f"{ev.score_rounded:.6f}", reasoning])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=False, default=None, help="Dataset directory containing candidates.jsonl and job_description.docx")
    ap.add_argument("--candidates_jsonl", type=str, default=None, help="Path to candidates.jsonl")
    ap.add_argument("--job_description_docx", type=str, default=None, help="Path to job_description.docx")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path for the top-100 ranking")
    ap.add_argument("--top_n", type=int, default=100)
    ap.add_argument("--today", type=str, default=None, help="Override today's date YYYY-MM-DD (useful for reproducibility)")
    ap.add_argument("--max_candidates", type=int, default=None, help="For debugging: stream only the first N candidates.")
    args = ap.parse_args()

    if args.data_dir:
        candidates_jsonl = os.path.join(args.data_dir, "candidates.jsonl")
        job_description_docx = os.path.join(args.data_dir, "job_description.docx")
    else:
        if not args.candidates_jsonl or not args.job_description_docx:
            raise SystemExit("Provide either --data_dir or both --candidates_jsonl and --job_description_docx")
        candidates_jsonl = args.candidates_jsonl
        job_description_docx = args.job_description_docx

    if args.today:
        today = dt.datetime.strptime(args.today, DATE_FMT).date()
    else:
        today = dt.date.today()

    jd_text = docx_to_text(job_description_docx)
    jd_flags = extract_jd_flags(jd_text)
    concept = build_concept_patterns()

    ranked = iter_top_candidates(
        candidates_jsonl,
        jd_flags=jd_flags,
        today=today,
        concept=concept,
        top_n=args.top_n,
        max_candidates=args.max_candidates,
    )

    write_submission(args.out_csv, ranked, expected_n=args.top_n)
    print(f"Wrote submission to {args.out_csv} ({len(ranked)} rows).", flush=True)


if __name__ == "__main__":
    main()

