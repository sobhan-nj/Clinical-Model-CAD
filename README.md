# Traceable Clinical CAD Engine (OpenRouter LLM + POMDP + KB RAG)

An evidence-based, traceable Computer-Aided Diagnosis (CAD) engine built for clinical diagnostic evaluation (30-year-old female nocturnal panic & organic mimic differential cases), running on **Claude 3.5 Haiku** or **Gemma 4-31B / 2-27B** via **OpenRouter** with a strict **5-action sequential budget** and **$3.00 USD spending cap**.

---

## Architecture

- **Pure LLM + Guideline RAG Sequential Planner ([cad_engine/engine.py](file:///c:/project/safavi%20game/cad_engine/engine.py)):**
  - When connected to OpenRouter (Haiku/Gemma), the LLM dynamically generates every question or specific exam/test request and its sequence from the dialogue + retrieved sections of [CLINICAL_GUIDELINES_KB.md](file:///c:/project/safavi%20game/CLINICAL_GUIDELINES_KB.md)—no rigid canned question scripts.
  - Every question displays its clinical rationale inline: `<Question> (Reason: <clinical rationale>)`.
- **Unified 5-Action Adaptive Budget:**
  - Enforces up to **5 total sequential actions** (`5` questions, `4` questions + `1` test, `3` questions + `2` tests, etc.).
- **Belief-Guided + BM25 Hybrid KB Retriever ([cad_engine/kb_retriever.py](file:///c:/project/safavi%20game/cad_engine/kb_retriever.py)):**
  - Indexes [CLINICAL_GUIDELINES_KB.md](file:///c:/project/safavi%20game/CLINICAL_GUIDELINES_KB.md) (and any `.md` files in `knowledge_base/`) covering DSM-5-TR, NICE CG113, 2015 ACC/AHA/HRS SVT, 2017 ACC/AHA/HRS Syncope/Presyncope, 2014 Endocrine Society Pheochromocytoma, 2009 Endocrine Society Hypoglycemia, 2016 ATA Hyperthyroidism, ESC PE (Wells/PERC), GINA 2023 Asthma, sleep/epilepsy mimics, SCAD/POTS/MVP/tox, and lab noise physiology.
- **OpenRouter Adapter & Cost Tracker ([cad_engine/llm_client.py](file:///c:/project/safavi%20game/cad_engine/llm_client.py)):**
  - First-class OpenRouter support (`anthropic/claude-3.5-haiku` default, plus `google/gemma-4-31b-it` / `google/gemma-2-27b-it` with automatic system-prompt folding for Gemma endpoints), direct Anthropic fallback, retry on `429`/`5xx`, and hard `$3.00` cutoff tracking.
- **Synthetic Lab Noise Filter:**
  - Automatically identifies physiological stress demargination (`WBC 10,000–14,500 /mcL` or `10.0–14.5 x10^3/mcL`), baseline `Ferritin 12–28 ng/mL`, isolated `ALT 33–50 U/L`, hyperventilation alkalosis (`pH 7.45–7.52`), and transient adrenergic `K+ 3.1–3.4 mEq/L`, while flagging true pathologic signals (`TSH < 0.1`, `Glucose < 55`, `D-dimer >= 500`, `BP >= 180/110`, `SVT/WPW ECG`).

---

## Quick Start

Install the single dependency (`pydantic`):
```bash
pip install pydantic
```

### 1. Terminal CLI (Recommended)
```bash
python run.py
```
- Choose **`1`** for **Claude 3.5 Haiku via OpenRouter** (or `2` for Gemma, `3` for Direct Anthropic, `4` for No-Key Rule-Based Test Fallback).
- Paste your OpenRouter key (`sk-or-...`) or set `OPENROUTER_API_KEY` in `.env` (see `.env.example`).
- Press Enter for hardcoded Case 1, or paste a custom Case 2/3 presentation.
- Outputs `final_cad_report.md`, `final_cad_report.json`, and a timestamped archive in `reports/`.

### 2. Local Web Dashboard
```bash
python api.py
```
Open **`http://localhost:8000/`** in your browser to configure your OpenRouter API key, switch cases, run the 5-step interview, submit lab/exam panels, watch live Bayesian belief bars and RAG citations update, and download the final Markdown report.

---

## Repository Layout

```text
├── run.py                      # Primary Terminal CLI (OpenRouter Haiku/Gemma + 5-action interview)
├── api.py                      # Localhost Web UI & REST API (http://localhost:8000/)
├── main.py                     # Secondary CLI entrypoint (delegates to run.py)
├── CLINICAL_GUIDELINES_KB.md   # Single-source-of-truth clinical guidelines & lab noise KB
├── requirements.txt            # Minimal dependency (pydantic>=2.0.0)
├── .env.example                # OpenRouter / Haiku environment template
├── cad_engine/
│   ├── engine.py               # Pure LLM + POMDP + KB RAG Clinical World Engine
│   ├── kb_retriever.py         # Zero-dependency Belief-Guided + BM25 Hybrid Retriever
│   ├── llm_client.py           # OpenRouter (Haiku/Gemma) & Anthropic adapter + $3.00 CostTracker
│   ├── protocols.py            # Case presets, likelihood ratios, fallback actions & decision trees
│   └── models.py               # Pydantic v2 schemas
├── tests/
│   └── test_cad_engine.py      # 12 automated self-play, mocked OpenRouter, CLI & Web UI tests
└── docs/                       # Historical v1 design notes & competition transcripts
```

---

## Running Automated Tests
```bash
python -m unittest discover -s tests -v
```
