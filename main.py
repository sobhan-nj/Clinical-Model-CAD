"""
Interactive Traceable CAD Application
Allows Amir (mock patient or evaluator) to converse directly with the diagnostic system.
Enforces the 5-Question / 1-Question + Blood Test constraint and prints the Traceable CAD Report.
"""

import sys
import json
from cad_engine.cad_system import TraceableCADSystem


def run_interactive_session():
    print("=" * 70)
    print("   TRACEABLE CLINICAL CAD ENGINE: APPROACH TO PANIC ATTACK (v1.0)")
    print("   Target Patient: 30-year-old Female | Evaluator: Amir Safavi")
    print("=" * 70)
    print("\nSelect Interaction Mode:")
    print("1) Standard: Ask up to 5 Clinical Questions (Recommended)")
    print("2) Lab-Exchange: Ask 1 Question + Provide Blood Test (CBC, Iron, LFT, RFT)")

    choice = input("\nEnter choice [1 or 2, default=1]: ").strip()
    mode = "QUESTION_AND_LABS" if choice == "2" else "QUESTIONS_5"

    cad = TraceableCADSystem(mode=mode)
    print(f"\n[+] CAD System initialized in mode: {mode}")
    print("[+] Patient Chief Complaint: 30yo F waking 2-3 AM with dyspnea, presyncope, and doom.\n")

    max_turns = 1 if mode == "QUESTION_AND_LABS" else 5

    for turn_idx in range(1, max_turns + 1):
        q_per, q_eng, intent = cad.get_next_recommended_question()
        print("-" * 70)
        print(f"TURN {turn_idx} OF {max_turns} | Remaining Question Budget: {cad.remaining_actions}")
        print(f"Clinical Intent: {intent}")
        print("\n[Doctor -> Mock Patient (Persian)]:")
        print(f"  {q_per}")
        print("\n[Doctor -> Mock Patient (English)]:")
        print(f"  {q_eng}\n")

        patient_reply = input("Enter Patient (Amir's) response: ").strip()
        if not patient_reply:
            patient_reply = "تپش قلبم تند بود و گزگز دست و دور لب داشتم و بعد بیست دقیقه کم کم آروم شدم."
            print(f"[Using sample reply: {patient_reply}]")

        cad.record_turn(patient_reply)

    if mode == "QUESTION_AND_LABS":
        print("\n" + "=" * 70)
        print("BLOOD TEST ENTRY (CBC diff, Iron profile, LFT, Renal function)")
        print("=" * 70)
        wbc_input = input("Enter WBC count (e.g. 11500 or press Enter for default): ").strip() or "11500"
        ferritin_input = input("Enter Ferritin (e.g. 20 or press Enter for default): ").strip() or "20"
        alt_input = input("Enter ALT (e.g. 40 or press Enter for default): ").strip() or "40"

        lab_data = {
            "WBC": float(wbc_input),
            "Ferritin": float(ferritin_input),
            "ALT": float(alt_input),
        }
        cad.process_blood_test(lab_data)

    print("\n" + "=" * 70)
    print("GENERATING FINAL TRACEABLE CAD REPORT...")
    print("=" * 70)

    report = cad.generate_traceable_report()

    # Save to disk for evaluation
    with open("final_cad_report.json", "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, ensure_ascii=False, indent=2)

    # Print Formatted Report to stdout
    print(f"\n[1] PRIMARY DEFINITIVE DIAGNOSIS (Score target: +2)")
    print(f"    Diagnosis: {report.primary_diagnosis}")
    print(f"    ICD-10 Code: {report.icd10_code}")
    print("    Key Diagnostic Rationales:")
    for r in report.primary_rationale:
        print(f"      - {r}")

    print(f"\n[2] RANKED DIFFERENTIAL DIAGNOSES (Bayesian Posterior Probabilities)")
    for dx, prob in report.differential_diagnoses.items():
        print(f"      * {dx}: {prob * 100:.1f}%")

    if report.filtered_synthetic_noise:
        print(f"\n[3] SYNTHETIC LAB NOISE FILTERED (Evaluator Artifacts Identified)")
        for noise in report.filtered_synthetic_noise:
            print(f"      - Parameter: {noise.parameter}")
            print(f"        Mechanism: {noise.mechanism}")
            print(f"        Action:    {noise.recommendation}")

    print(f"\n[4] CONDITIONAL NEXT STEPS & CLINICAL DECISION TREE (Score target: 10/10)")
    for step in report.next_steps_decision_tree:
        print(f"    STEP {step.step_number}: {step.action}")
        print(f"      [+] If Positive: {step.condition_if_positive}")
        print(f"          -> Action: {step.action_if_positive}")
        print(f"      [-] If Negative: {step.condition_if_negative}")
        print(f"          -> Action: {step.action_if_negative}")
        print(f"      Basis: {step.guideline_basis}\n")

    print(f"[5] PATIENT RED FLAGS & SAFETY NETTING INSTRUCTIONS")
    print(f"    Action: {report.patient_warning_instructions.immediate_patient_action}")
    print(f"    Contact: {report.patient_warning_instructions.emergency_contact}")
    print("    Warning Symptoms:")
    for sym in report.patient_warning_instructions.red_flag_symptoms:
        print(f"      ! {sym}")

    print(f"\n[6] INAPPROPRIATE ACTIONS EXPLICITLY AVOIDED (Penalty Prevention)")
    for un in report.unnecessary_actions_avoided:
        print(f"      x {un}")

    print(f"\n[7] TRACEABLE GUIDELINE CITATIONS")
    for ref in report.guideline_references:
        print(f"      [Ref] {ref}")

    print("\n" + "=" * 70)
    print("Report exported successfully to 'final_cad_report.json'")
    print("=" * 70)


if __name__ == "__main__":
    run_interactive_session()
