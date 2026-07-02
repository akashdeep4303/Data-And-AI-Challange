# Intelligent Candidate Discovery & Ranking

> **Rank candidates the way a great recruiter would** — not by keyword matching, but by understanding who genuinely fits the role.

An offline, CPU-only ranking system built for the [Redrob AI Hackathon](https://redrob.ai): it reads a job description, evaluates ~100K candidate profiles with behavioral signals, and delivers a trusted top-100 shortlist with evidence-backed reasoning.

---

## The Problem

Recruiters sift through hundreds of profiles and still miss the right person. Keyword filters can't see what actually matters:

- A **Marketing Manager** with 9 AI skills listed is not an **AI Engineer**
- A perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% response rate is **not actually available**
- Someone who built recommendation systems at a product company may never use the words "RAG" or "Pinecone" — but they're a fit

This system is designed around that gap between **what the JD says** and **what the JD means**.

---

## Target Role

The released job description is for a **Senior AI Engineer — Founding Team** at Redrob AI:

| Dimension | What matters |
|-----------|--------------|
| **Core mandate** | Own the intelligence layer: ranking, retrieval, and matching systems |
| **Must-haves** | Embeddings-based retrieval, vector DB / hybrid search, strong Python, ranking evaluation (NDCG, MRR, MAP) |
| **Nice-to-haves** | LLM fine-tuning (LoRA/PEFT), learning-to-rank, HR-tech exposure |
| **Disqualifiers** | Pure research without production, LangChain-only profiles, consulting-only careers, CV/speech without NLP/IR |
| **Behavioral** | Active on platform, responds to recruiters, reasonable notice period |

---

## Solution at a Glance

```
┌─────────────────┐     ┌──────────────────────┐     ┌─────────────────┐
│  Job Description │ ──▶ │  Hybrid Evidence      │ ──▶ │  Top-100 CSV    │
│  (DOCX)          │     │  Scorer (per candidate)│     │  + Reasoning    │
└─────────────────┘     └──────────────────────┘     └─────────────────┘
         │                          ▲
         │                          │
         ▼                          │
┌─────────────────────────────────────────────────────────────────────────┐
│  candidates.jsonl  (~100K profiles, streamed line-by-line)            │
│  profile · career_history · skills · redrob_signals (23 behavioral)     │
└─────────────────────────────────────────────────────────────────────────┘
```

**Design principles:**

- **No hosted LLMs** — runs entirely on CPU in under 5 minutes
- **Streams the full pool** — only keeps top-100 in memory via a min-heap
- **Evidence over keywords** — blends skill assessments, career narratives, and behavioral signals
- **Honest reasoning** — every claim in the output maps to something in the candidate's profile

---

## System Architecture

```mermaid
flowchart TB
    subgraph Inputs
        JD["📄 job_description.docx"]
        CAND["📋 candidates.jsonl<br/>(~100K profiles)"]
    end

    subgraph "Phase 1 — Understand the Role"
        PARSE["Parse DOCX → plain text"]
        FLAGS["Extract JD requirement flags<br/>(retrieval, eval, LLM, behavioral)"]
        CONCEPT["Build concept patterns<br/>(skills, markers, disqualifiers)"]
        JD --> PARSE --> FLAGS
        PARSE --> CONCEPT
    end

    subgraph "Phase 2 — Score Every Candidate"
        STREAM["Stream JSONL line-by-line"]
        SCORE["compute_candidate_score()"]
        HEAP["Min-heap: keep top-100 only"]
        CAND --> STREAM --> SCORE --> HEAP
        FLAGS -.-> SCORE
        CONCEPT -.-> SCORE
    end

    subgraph "Phase 3 — Produce Submission"
        SORT["Sort by score ↓, candidate_id ↑"]
        REASON["craft_reasoning() per candidate"]
        CSV["submission.csv<br/>candidate_id, rank, score, reasoning"]
        HEAP --> SORT --> REASON --> CSV
    end

    style JD fill:#e8f4fd
    style CAND fill:#e8f4fd
    style CSV fill:#d4edda
```

---

## Scoring Pipeline

Each candidate receives a composite score from two pillars: **role fit** (72%) and **availability** (28%).

```mermaid
flowchart LR
    subgraph "Role Fit (72%)"
        direction TB
        R1["Retrieval / Ranking<br/>35%"]
        R2["LLM / Fine-tuning<br/>20%"]
        R3["Evaluation frameworks<br/>15%"]
        R4["Python<br/>10%"]
        R5["Production shipping<br/>10%"]
        R6["Experience band 5–9y<br/>10%"]
        RF["role_fit × disq_factor"]
        R1 & R2 & R3 & R4 & R5 & R6 --> RF
    end

    subgraph "Availability (28%)"
        direction TB
        A1["Open to work<br/>35%"]
        A2["Recency of login<br/>20%"]
        A3["Recruiter response rate<br/>20%"]
        A4["Response time<br/>10%"]
        A5["Notice period<br/>10%"]
        A6["Interview completion<br/>5%"]
        A7["+ Engagement blend<br/>15%"]
        AV["availability_score"]
        A1 & A2 & A3 & A4 & A5 & A6 --> AV
        A7 --> AV
    end

    RF --> FINAL["final_score"]
    AV --> FINAL

    style FINAL fill:#fff3cd,stroke:#856404
```

### Where evidence comes from

| Signal | Sources |
|--------|---------|
| **Retrieval / ranking** | `skill_assessment_scores` (FAISS, Pinecone, Qdrant, NLP, BM25, Recommendation Systems) + text markers in profile/career |
| **LLM depth** | Assessments (Fine-tuning LLMs, PEFT, LoRA) + narrative markers (fine-tuning, prompt engineering) |
| **Evaluation** | Career descriptions mentioning NDCG, MRR, MAP, A/B tests, offline benchmarks |
| **Python** | Skills list + profile text |
| **Shipping** | Career history: "deployed", "production", "real users", "end-to-end" |
| **Behavioral** | All 23 `redrob_signals` fields (response rate, last active, notice period, etc.) |

### Disqualifier down-weighting

Profiles that match known anti-patterns from the JD are penalized via a multiplicative `disq_factor`:

```mermaid
flowchart TD
    START["Candidate profile"] --> CHECK1{Non-technical title<br/>+ weak retrieval?}
    CHECK1 -->|Yes| P1["×0.55"]
    CHECK1 -->|No| CHECK2
    P1 --> CHECK2{Research-only<br/>without shipping cues?}
    CHECK2 -->|Yes| P2["×0.75"]
    CHECK2 -->|No| CHECK3
    P2 --> CHECK3{Consulting-only career<br/>+ weak retrieval?}
    CHECK3 -->|Yes| P3["×0.70"]
    CHECK3 -->|No| CHECK4
    P3 --> CHECK4{LangChain-heavy<br/>without eval depth?}
    CHECK4 -->|Yes| P4["×0.80"]
    CHECK4 -->|No| CHECK5
    P4 --> CHECK5{CV/speech skills<br/>without retrieval?}
    CHECK5 -->|Yes| P5["×0.75"]
    CHECK5 -->|No| CHECK6
    P5 --> CHECK6{Notice > 60 days?}
    CHECK6 -->|Yes| P6["×0.92"]
    CHECK6 -->|No| OUT["Apply to role_fit"]
    P6 --> OUT

    style START fill:#e8f4fd
    style OUT fill:#d4edda
```

---

## Project Structure

```
runs/
├── build_submission.py    # End-to-end ranker (DOCX parse → score → CSV)
├── submission.csv         # Generated top-100 ranking (challenge output)
├── submission_smoke.csv   # Debug output (smaller run)
└── README.md              # This file
```

**Dependencies:** Python 3.10+, `orjson` (fast JSON parsing). No GPU, no network calls.

---

## Quick Start

### 1. Generate the submission

```bash
python3 build_submission.py \
  --data_dir "/path/to/India_runs_data_and_ai_challenge" \
  --out_csv "./submission.csv" \
  --top_n 100 \
  --today "2026-06-17"
```

The full ~100K candidate pool completes in **~13 seconds** on a modern CPU.

### 2. Validate the output

```bash
python3 /path/to/validate_submission.py ./submission.csv
# → Submission is valid.
```

### 3. Smoke test (optional)

Run on a subset before the full pool:

```bash
python3 build_submission.py \
  --data_dir "/path/to/dataset" \
  --out_csv "./submission_smoke.csv" \
  --top_n 10 \
  --max_candidates 500 \
  --today "2026-06-17"
```

---

## CLI Reference

| Flag | Required | Description |
|------|----------|-------------|
| `--data_dir` | One of data_dir or paths | Directory containing `candidates.jsonl` and `job_description.docx` |
| `--candidates_jsonl` | Alt. to data_dir | Direct path to candidates file |
| `--job_description_docx` | Alt. to data_dir | Direct path to job description |
| `--out_csv` | **Yes** | Output CSV path |
| `--top_n` | No (default: 100) | Number of candidates to rank |
| `--today` | No | Override today's date (`YYYY-MM-DD`) for deterministic recency scoring |
| `--max_candidates` | No | Debug: process only first N candidates |

---

## Output Format

The submission CSV has exactly **101 rows** (1 header + 100 data rows):

```csv
candidate_id,rank,score,reasoning
CAND_0004989,1,0.549845,"Strong retrieval/ranking signals via FAISS, Pinecone. Evaluation experience is reflected by mentions of offline, online, a/b. Python strength is indicated in skills. Recently active (last active 2026-05-24), recruiter response rate 0.91, and response-time signal at 76.1 hours. Notice period 60d; prefers flexible; open to relocate."
...
```

**Rules enforced:**

- Ranks 1–100 appear exactly once
- Scores are monotonically non-increasing
- Ties broken by `candidate_id` ascending
- Reasoning references specific facts from the candidate profile (no hallucination)

---

## Challenge Constraints Compliance

| Constraint | Status |
|------------|--------|
| CPU only (no GPU) | ✅ Pure Python + orjson |
| No external API calls | ✅ Fully offline |
| Runtime ≤ 5 minutes | ✅ ~13s for full pool |
| Memory ≤ 16 GB | ✅ Streams JSONL; heap holds 100 candidates |
| Disk ≤ 5 GB intermediate | ✅ No embeddings index or model weights |

---

## Why Not Keyword Matching?

The challenge dataset is explicitly designed with traps:

| Trap | What keyword matching does | What this system does |
|------|---------------------------|----------------------|
| **Skill stuffing** | Ranks Marketing Managers with 9 AI skills highly | Checks title + career narrative; penalizes non-technical profiles |
| **Inactive candidates** | Ignores behavioral signals | Weighs response rate, recency, open-to-work flag at 28% |
| **Framework tourists** | Ranks LangChain tutorial profiles | Penalizes LangChain without retrieval/eval depth |
| **Hidden fit** | Misses candidates who built rec systems but don't say "RAG" | Matches career descriptions for shipping/production evidence |

---

## Scoring Formula (Reference)

```
role_fit = 0.35·retrieval + 0.20·llm + 0.15·eval + 0.10·python + 0.10·shipping + 0.10·experience

availability = 0.85·(0.35·open_to_work + 0.20·recency + 0.20·response_rate
                      + 0.10·response_time + 0.10·notice + 0.05·interview)
             + 0.15·engagement

final_score = 0.72 · (role_fit × disq_factor) + 0.28 · availability
```

Each sub-score is normalized to `[0, 1]` using assessment scores (0–100), term-density heuristics, and logistic-style transforms for behavioral signals.

---

## Evaluation Metrics (Challenge Scoring)

Submissions are scored against hidden ground truth:

| Metric | Weight | Measures |
|--------|--------|----------|
| NDCG@10 | 50% | Quality of top-10 picks |
| NDCG@50 | 30% | Quality of top-50 picks |
| MAP | 15% | Precision across relevance levels |
| P@10 | 5% | Fraction of top-10 that are relevant |

---

## License

Built for the Redrob Intelligent Candidate Discovery & Ranking Challenge.
