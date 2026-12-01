"""
Traceable Clinical CAD Engine - Unified Terminal CLI
Powered by ClinicalWorldEngine (POMDP Belief State + KB Hybrid RAG + OpenRouter Haiku/Gemma).
"""

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from cad_engine.engine import ClinicalWorldEngine, format_report_markdown
from cad_engine.kb_retriever import KBRetriever
from cad_engine.llm_client import CostTracker, LLMClient
from cad_engine.models import BudgetMode
from cad_engine.protocols import CASE_PRESETS


def load_env_file(path: str = ".env"):
    """Loads .env values without overwriting existing shell environment variables."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def prompt_llm_client(tracker: CostTracker) -> LLMClient:
    load_env_file()
    print("=" * 76)
    print("        TRACEABLE CLINICAL CAD ENGINE (OPENROUTER + CLINICAL KB RAG)")
    print("             Evaluator / Mock Patient: Amir Safavi")
    print("=" * 76)

    env_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or ""
    if env_key == "your_api_key_here":
        env_key = ""

    print("\nSelect LLM Model (Budget: Max 5 Sequential Questions or Specific Tests):")
    print("  1) Claude 3.5 Haiku via OpenRouter (anthropic/claude-3.5-haiku) [Default]")
    print("  2) Gemma 4-31B / 2-27B via OpenRouter (google/gemma-4-31b-it)")
    print("  3) Claude 3.5 Haiku via Direct Anthropic API")
    print("  4) No-Key Rule-Based Test Fallback (Deterministic only — NOT an LLM)")

    choice = input("\nModel choice [1-4, default=1]: ").strip() or "1"

    if choice == "1":
        if env_key:
            print("[+] Loaded OpenRouter API key from environment / .env")
        api_key = env_key or input("Enter OpenRouter API Key (sk-or-...): ").strip()
        if not api_key:
            print("[!] No OpenRouter key provided -> falling back to No-Key Rule-Based Mode (Not LLM).")
            return LLMClient(provider="fallback", tracker=tracker)
        return LLMClient(provider="openrouter", model_name="anthropic/claude-3.5-haiku", api_key=api_key, tracker=tracker)

    if choice == "2":
        api_key = env_key or input("Enter OpenRouter API Key (sk-or-...): ").strip()
        if not api_key:
            print("[!] No OpenRouter key provided -> falling back to No-Key Rule-Based Mode (Not LLM).")
            return LLMClient(provider="fallback", tracker=tracker)
        model = input("Model slug [default=google/gemma-4-31b-it]: ").strip() or "google/gemma-4-31b-it"
        return LLMClient(provider="openrouter", model_name=model, api_key=api_key, tracker=tracker)

    if choice == "3":
        anth_key = os.getenv("ANTHROPIC_API_KEY") or env_key
        if not anth_key:
            anth_key = input("Enter Anthropic API Key (sk-ant-...): ").strip()
        if not anth_key:
            print("[!] No Anthropic key provided -> falling back to No-Key Rule-Based Mode (Not LLM).")
            return LLMClient(provider="fallback", tracker=tracker)
        return LLMClient(provider="anthropic", model_name="claude-3-5-haiku-20241022", api_key=anth_key, tracker=tracker)

    print("\n[+] Running in No-Key Deterministic Rule-Based Fallback (Not an LLM).")
    return LLMClient(provider="fallback", tracker=tracker)


def prompt_case() -> tuple[str, Optional[str]]:
    print("\nCase Presentation (Press Enter for Case 1, or paste custom Case 2/3 text):")
    print(f"  Default Case 1: {CASE_PRESETS['CASE_1'].chief_complaint_en}")
    entered = input("\nPress Enter for Case 1, or paste custom chief complaint: ").strip()
    if entered:
        return "CASE_2_TEMPLATE", entered
    return "CASE_1", None


def prompt_lab_values() -> Dict[str, Any]:
    print("  Enter lab/exam values (leave blank to skip a field, or paste free text next):")
    labs: Dict[str, Any] = {}
    fields = [
        ("WBC", "WBC (e.g. 11500 or 11.5)"),
        ("Hb", "Hemoglobin g/dL (if checked)"),
        ("Ferritin", "Ferritin ng/mL (e.g. 20)"),
        ("ALT", "ALT U/L (e.g. 40)"),
        ("Cr", "Creatinine mg/dL (if checked)"),
        ("TSH", "TSH mIU/L (if checked)"),
        ("Glucose", "Glucose mg/dL (if checked)"),
        ("Metanephrines", "Metanephrines (e.g. normal or elevated)"),
        ("D_dimer", "D-dimer ng/mL (if checked)"),
        ("BP", "BP mmHg (e.g. 120/80 or 200/115)"),
        ("pH", "pH (if ABG/VBG checked)"),
        ("K", "Potassium mEq/L"),
    ]
    for key, label in fields:
        val = input(f"    {label}: ").strip()
        if val:
            labs[key] = val
    return labs


def run_cli():
    tracker = CostTracker(max_budget_usd=3.00)
    client = prompt_llm_client(tracker)
    case_id, custom_text = prompt_case()
    budget_mode: BudgetMode = "ADAPTIVE_5"
    kb = KBRetriever()

    engine = ClinicalWorldEngine(
        case_id=case_id,
        custom_presentation=custom_text,
        budget_mode=budget_mode,
        llm_client=client,
        kb_retriever=kb,
    )

    print("\n" + "=" * 76)
    mode_label = client.model_name if client.is_live else "No-Key Rule-Based Fallback (Not LLM)"
    print(f"SESSION READY | Budget: Up to 5 Questions/Tests | Engine: {mode_label}")
    print(f"KB Chunks Indexed: {len(kb.chunks)} | Spending Cap: ${tracker.MAX_BUDGET_USD:.2f} USD")
    print(f"Presentation: {engine.patient_presentation}")
    print("=" * 76)

    while True:
        next_turn = engine.get_next_action()
        if next_turn is None:
            break

        top3 = sorted(engine.beliefs.items(), key=lambda x: x[1], reverse=True)[:3]
        top3_str = " | ".join(f"{k}: {v*100:.0f}%" for k, v in top3)
        cost = tracker.summary()

        if engine.last_llm_error:
            print(f"\n[!] LLM API WARNING: {engine.last_llm_error}")
            print("[!] Check your API key / credits / network. Using fallback for this step.")

        print("\n" + "-" * 76)
        print(
            f"[Turn {next_turn.turn_index}/{engine.max_actions} | "
            f"Used: {engine.questions_used}Q + {engine.tests_used}T | Remaining after this: {engine.remaining_actions - 1} | "
            f"Type: {next_turn.action_kind} ({next_turn.action_id}) | "
            f"Spend: ${cost['total_cost_usd']:.5f}/${cost['budget_limit_usd']:.2f}]"
        )
        print(f"Beliefs: {top3_str}")
        print(f"KB Grounding: {'; '.join(next_turn.guideline_refs[:2])}")
        print(f"\n[Doctor]: {next_turn.question_english} (Reason: {next_turn.clinical_objective})")
        print("-" * 76)

        if next_turn.action_kind == "EXAM_OR_LAB":
            while True:
                reply = input("Enter lab/exam result (or type 'form' for fields, or 'final report'): ").strip()
                if reply:
                    break
                print("[!] Please paste the test/exam result, type 'form', or type 'final report'.")
            if reply.lower() in ("final report", "give diagnosis", "done", "stop"):
                engine.concluded = True
                break
            if reply.lower() == "form":
                labs = prompt_lab_values()
                notes = input("  Additional ECG/exam notes (optional): ").strip()
                turn_rec = engine.submit_labs(labs, summary_note=notes)
            else:
                turn_rec = engine.submit_reply(reply)
        else:
            reply = input("Patient (Amir) reply (or type 'labs' / 'final report'): ").strip()
            if reply.lower() in ("final report", "give diagnosis", "done", "stop"):
                engine.concluded = True
                break
            if reply.lower() == "labs":
                labs = prompt_lab_values()
                turn_rec = engine.submit_labs(labs)
            else:
                if not reply:
                    reply = "Yes, tingling around lips and fingers, peaked in 10 minutes, gradual heartbeat."
                    print(f"[Default sample reply used: {reply}]")
                turn_rec = engine.submit_reply(reply)

        if turn_rec.extracted_observations:
            print("\n  [Extracted Observations]:")
            for obs in turn_rec.extracted_observations:
                print(f"    - {obs.feature_id}: {obs.polarity} ({obs.guideline_ref})")
        if engine.noise_artifacts:
            print("  [Lab Noise Filtered]:")
            for n in engine.noise_artifacts.values():
                print(f"    - {n.parameter} ({n.observed_value}) -> {n.classification}")

    print("\n[*] Generating Final Traceable CAD Report...")
    report = engine.generate_final_report()
    if engine.last_llm_error:
        print(f"[!] LLM API WARNING during report generation: {engine.last_llm_error}")
    cost = tracker.summary()
    md_text = format_report_markdown(report, cost_summary=cost)

    print("\n" + md_text)

    with open("final_cad_report.md", "w", encoding="utf-8") as f:
        f.write(md_text)
    with open("final_cad_report.json", "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, ensure_ascii=False, indent=2)

    os.makedirs("reports", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    arch_md = os.path.join("reports", f"{report.case_id}_{ts}.md")
    arch_json = os.path.join("reports", f"{report.case_id}_{ts}.json")
    with open(arch_md, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(arch_json, "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, ensure_ascii=False, indent=2)

    print(f"\n[+] Saved 'final_cad_report.md' & 'final_cad_report.json' (Archived: '{arch_md}')")
    print(f"[+] Total Tokens: {cost['total_tokens']} | Total Spend: ${cost['total_cost_usd']:.5f} / ${cost['budget_limit_usd']:.2f} USD")


if __name__ == "__main__":
    try:
        run_cli()
    except KeyboardInterrupt:
        print("\nSession ended by user.")
        sys.exit(0)
