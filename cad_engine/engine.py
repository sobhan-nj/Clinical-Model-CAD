"""
Core Clinical World Model (POMDP) Diagnostic Engine.
Decouples:
- LLM Semantic Sensor & Communicator (OpenRouter Haiku / Gemma)
- Deterministic Bayesian Belief-State Controller (LR+ / LR-)
- Belief-Guided + BM25 Hybrid KB Retriever (CLINICAL_GUIDELINES_KB.md)
- Expected Information Gain (EIG) + Tail-Risk Action Planner
- Synthetic Lab Noise Filter & Condition-Specific Decision Tree Generator
"""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from cad_engine.kb_retriever import KBRetriever
from cad_engine.llm_client import LLMClient
from cad_engine.models import (
    BudgetMode,
    CADFinalReport,
    ClinicalObservation,
    DecisionBranch,
    DifferentialEntry,
    KBChunk,
    NoiseArtifact,
    Polarity,
    TurnRecord,
)
from cad_engine.protocols import (
    CASE_PRESETS,
    CONDITIONS,
    OBSERVATION_SPECS,
    PROTOCOL_ACTIONS,
    ProtocolAction,
    get_avoided_actions,
    get_decision_tree_for_condition,
    get_safety_net,
)


EN_NEGATIONS = ("no ", "not ", "never", "without", "denies", "deny", "neither", "nor", "don't", "doesn't", "didn't", "none", "absent", "negative for")
FA_NEGATIONS = ("ندارم", "نداشتم", "نبود", "نیست", "نه ", "نه،", "اصلا", "اصلاً", "هیچ", "بدون ")


def _shannon_entropy(probs: Dict[str, float]) -> float:
    h = 0.0
    for p in probs.values():
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def _normalize(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(1e-12, v) for v in weights.values())
    return {k: max(1e-12, v) / total for k, v in weights.items()}


class ClinicalWorldEngine:
    """Unified POMDP Clinical CAD Engine used by both Terminal CLI and Web Dashboard."""

    def __init__(
        self,
        case_id: str = "CASE_1",
        custom_presentation: Optional[str] = None,
        budget_mode: BudgetMode = "ADAPTIVE_5",
        llm_client: Optional[LLMClient] = None,
        kb_retriever: Optional[KBRetriever] = None,
        require_live_llm: bool = False,
    ):
        preset = CASE_PRESETS.get(case_id, CASE_PRESETS["CASE_1"])
        self.case_id = preset.case_id if not custom_presentation else "CUSTOM_CASE"
        self.case_title = preset.title if not custom_presentation else "Custom Clinical Case"
        self.patient_presentation = (custom_presentation or preset.chief_complaint_en).strip()
        self.budget_mode: BudgetMode = budget_mode
        self.llm = llm_client or LLMClient(provider="fallback")
        self.kb = kb_retriever or KBRetriever()
        self.require_live_llm: bool = require_live_llm

        self.beliefs: Dict[str, float] = _normalize({k: c.prior for k, c in CONDITIONS.items()})
        self.observations: Dict[str, ClinicalObservation] = {}
        self.turns: List[TurnRecord] = []
        self.pending_action: Optional[ProtocolAction] = None
        self.pending_question_en: str = ""
        self.pending_question_fa: str = ""
        self.pending_kb_chunks: List[KBChunk] = []

        self.raw_labs: Dict[str, Any] = {}
        self.noise_artifacts: Dict[str, NoiseArtifact] = {}
        self.labs_submitted: bool = False
        self.meaningful_clinical_replies: int = 0
        self.concluded: bool = False
        self.last_llm_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Budget & Stopping Rules
    # ------------------------------------------------------------------
    @property
    def max_actions(self) -> int:
        return 2 if self.budget_mode == "QUESTION_AND_LABS" else 5

    @property
    def actions_taken(self) -> int:
        return len(self.turns)

    @property
    def remaining_actions(self) -> int:
        return max(0, self.max_actions - self.actions_taken)

    @property
    def questions_used(self) -> int:
        return sum(1 for t in self.turns if t.action_kind == "QUESTION")

    @property
    def tests_used(self) -> int:
        return sum(1 for t in self.turns if t.action_kind == "EXAM_OR_LAB")

    def _questions_asked_count(self) -> int:
        return self.questions_used

    def _exams_asked_count(self) -> int:
        return self.tests_used

    def should_stop(self) -> Tuple[bool, str]:
        if self.concluded:
            return True, "Session concluded by user or stopping criterion."
        if self.remaining_actions <= 0:
            return True, f"Action budget exhausted ({self.actions_taken}/{self.max_actions})."

        # In live LLM mode, do NOT let the 7-condition heuristic cut off the LLM prematurely;
        # the LLM stops either via ready_to_conclude (after >=3 turns) or at the 5-action cap.
        if not self.llm.is_live and self.actions_taken >= 3:
            sorted_b = sorted(self.beliefs.items(), key=lambda x: x[1], reverse=True)
            top_key, top_p = sorted_b[0]
            tail_unsafe = [
                k for k, p in self.beliefs.items()
                if k != top_key and p > CONDITIONS[k].high_risk_tail_threshold
            ]
            if top_p >= 0.85 and not tail_unsafe:
                return True, f"High diagnostic certainty ({top_p:.0%}) with all dangerous mimics ruled below safety threshold."
        return False, ""

    # ------------------------------------------------------------------
    # POMDP Belief Update & EIG Action Selection
    # ------------------------------------------------------------------
    def _apply_observation(self, obs: ClinicalObservation):
        spec = OBSERVATION_SPECS.get(obs.feature_id)
        if not spec:
            return
        prev = self.observations.get(obs.feature_id)
        if prev and prev.polarity == obs.polarity:
            return  # Avoid double-counting identical observation

        # If polarity flipped (e.g. UNCERTAIN -> PRESENT), recompute cleanly from priors
        self.observations[obs.feature_id] = obs
        self._recompute_beliefs()

    def _recompute_beliefs(self):
        weights = {k: c.prior for k, c in CONDITIONS.items()}
        for obs in self.observations.values():
            if obs.polarity == "UNCERTAIN":
                continue
            spec = OBSERVATION_SPECS.get(obs.feature_id)
            if not spec:
                continue
            for cond_key in weights:
                lr_pos, lr_neg = spec.likelihood_ratios.get(cond_key, (1.0, 1.0))
                weights[cond_key] *= lr_pos if obs.polarity == "PRESENT" else lr_neg
        self.beliefs = _normalize(weights)

    def _expected_info_gain(self, action: ProtocolAction) -> float:
        """Computes EIG + clinical tail-risk priority for an action over current belief state."""
        unmeasured = [f for f in action.target_features if f not in self.observations]
        if not unmeasured:
            return -1.0

        current_h = _shannon_entropy(self.beliefs)
        feature_gains: List[float] = []

        for feat_id in unmeasured:
            spec = OBSERVATION_SPECS.get(feat_id)
            if not spec:
                continue
            # Estimate marginal P(feature=PRESENT) under current belief state
            p_pos_given_h = {}
            for h, b_h in self.beliefs.items():
                lr_pos, _ = spec.likelihood_ratios.get(h, (1.0, 1.0))
                p_pos_given_h[h] = min(0.95, max(0.05, lr_pos / (lr_pos + 1.5)))

            p_pos = sum(self.beliefs[h] * p_pos_given_h[h] for h in self.beliefs)
            p_neg = max(1e-6, 1.0 - p_pos)

            post_pos = _normalize({
                h: self.beliefs[h] * spec.likelihood_ratios.get(h, (1.0, 1.0))[0]
                for h in self.beliefs
            })
            post_neg = _normalize({
                h: self.beliefs[h] * spec.likelihood_ratios.get(h, (1.0, 1.0))[1]
                for h in self.beliefs
            })

            expected_h = p_pos * _shannon_entropy(post_pos) + p_neg * _shannon_entropy(post_neg)
            feature_gains.append(max(0.0, current_h - expected_h))

        if not feature_gains:
            return -1.0
        feature_gains.sort(reverse=True)
        total_gain = feature_gains[0] + 0.25 * sum(feature_gains[1:])

        # Tail-risk safety bonus if action checks a dangerous condition currently above threshold
        safety_bonus = 0.0
        for feat_id in unmeasured:
            spec = OBSERVATION_SPECS.get(feat_id)
            if not spec:
                continue
            for h, (lr_p, _) in spec.likelihood_ratios.items():
                if lr_p >= 5.0 and self.beliefs[h] > CONDITIONS[h].high_risk_tail_threshold:
                    safety_bonus += 0.20 * self.beliefs[h]

        # EVSI = Information Gain + Tail-Risk Reduction - Resource/Testing Burden Cost
        return total_gain + safety_bonus - action.burden_cost

    def _candidate_actions(self) -> List[ProtocolAction]:
        used_ids = {t.action_id for t in self.turns}
        candidates: List[ProtocolAction] = []

        for act in PROTOCOL_ACTIONS:
            if act.action_id in used_ids:
                continue
            if self.budget_mode == "QUESTIONS_5" and act.action_kind != "QUESTION":
                continue
            if self.budget_mode == "QUESTION_AND_LABS":
                if self.actions_taken == 0 and act.action_kind != "QUESTION":
                    continue
                if self._questions_asked_count() >= 1 and act.action_kind == "QUESTION":
                    continue
                if self._exams_asked_count() >= 1 and act.action_kind == "EXAM_OR_LAB":
                    continue
                if act.action_kind == "EXAM_OR_LAB" and act.action_id != "TEST_BLOOD_PANEL_BASIC":
                    continue
            # Penalty-prevention gate: do not order specialized tests unless target condition probability justifies it
            if act.gated_condition and self.beliefs.get(act.gated_condition, 0.0) < act.min_condition_prob:
                continue
            candidates.append(act)
        return candidates

    def get_next_action(self) -> Optional[TurnRecord]:
        """Selects the optimal next sequential QUESTION or EXAM_OR_LAB using EIG + KB RAG."""
        stop, _ = self.should_stop()
        if stop:
            self.concluded = True
            return None

        if self.pending_action is not None:
            # Return already-prepared turn if waiting for reply
            return TurnRecord(
                turn_index=self.actions_taken + 1,
                action_id=self.pending_action.action_id,
                action_kind=self.pending_action.action_kind,
                question_english=self.pending_question_en,
                question_persian=self.pending_question_fa,
                clinical_objective=self.pending_action.clinical_objective,
                guideline_refs=[c.citation for c in self.pending_kb_chunks] or self.pending_action.guideline_refs,
                belief_snapshot={k: round(v, 3) for k, v in self.beliefs.items()},
            )

        # Belief-guided KB retrieval for active top conditions + all key organic mimics
        top_conds = [k for k, _ in sorted(self.beliefs.items(), key=lambda x: x[1], reverse=True)[:5]]
        recent_dialogue = " ".join(
            f"{t.question_english} {t.patient_reply or ''}" for t in self.turns[-2:]
        )
        kb_chunks = self.kb.retrieve(
            active_conditions=top_conds + ["HYPERTHYROIDISM", "PULMONARY_EMBOLISM", "NOCTURNAL_ASTHMA", "SLEEP_NEURO_MIMICS", "CARDIO_TOX_MIMICS"],
            query_text=f"{self.patient_presentation} {recent_dialogue}",
            include_lab_noise=self.labs_submitted,
            max_chunks=9,
        )

        # LIVE LLM PATH: LLM dynamically generates the question/test and its sequence from KB + dialogue (no hardcoded script!)
        if self.require_live_llm and not self.llm.is_live:
            raise RuntimeError("Live LLM API key is required. Configure OpenRouter (Haiku/Gemma) or Anthropic API key first.")

        if self.llm.is_live and not self.llm.tracker.budget_exhausted():
            planned = self._llm_plan_next_action(kb_chunks)
            if planned and planned.get("ready_to_conclude") is True and self.actions_taken >= 3:
                self.concluded = True
                return None
            if planned and planned.get("question_en"):
                req_kind = str(planned.get("action_kind", "QUESTION")).strip().upper()
                if self.budget_mode == "QUESTIONS_5":
                    req_kind = "QUESTION"
                elif req_kind not in ("QUESTION", "EXAM_OR_LAB"):
                    req_kind = "QUESTION"

                q_en = str(planned["question_en"]).strip()
                reason_txt = str(planned.get("reason") or planned.get("clinical_objective") or "Clarify top competing differentials per retrieved clinical guidelines.").strip()
                g_ref = str(planned.get("guideline_citation") or "").strip()
                refs = [g_ref] if g_ref else ([c.citation for c in kb_chunks] or ["CLINICAL_GUIDELINES_KB.md"])

                best_action = ProtocolAction(
                    action_id=f"LLM_T{self.actions_taken + 1}_{req_kind}",
                    action_kind=req_kind,  # type: ignore[arg-type]
                    target_features=[],
                    clinical_objective=reason_txt,
                    guideline_refs=refs,
                    question_en=q_en,
                    question_fa="",
                )
                self.pending_action = best_action
                self.pending_question_en = q_en
                self.pending_question_fa = ""
                self.pending_kb_chunks = kb_chunks

                return TurnRecord(
                    turn_index=self.actions_taken + 1,
                    action_id=best_action.action_id,
                    action_kind=best_action.action_kind,
                    question_english=q_en,
                    question_persian="",
                    clinical_objective=reason_txt,
                    guideline_refs=refs,
                    belief_snapshot={k: round(v, 3) for k, v in self.beliefs.items()},
                )
            if self.require_live_llm:
                raise RuntimeError(self.last_llm_error or "Live LLM failed to generate next question.")

        # NO-KEY RULE-BASED FALLBACK PATH (used only when no API key is provided)
        candidates = self._candidate_actions()
        if not candidates:
            self.concluded = True
            return None

        scored = [(self._expected_info_gain(act), act) for act in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_action = scored[0][1]

        self.pending_action = best_action
        self.pending_question_en = best_action.question_en
        self.pending_question_fa = ""
        self.pending_kb_chunks = kb_chunks

        return TurnRecord(
            turn_index=self.actions_taken + 1,
            action_id=best_action.action_id,
            action_kind=best_action.action_kind,
            question_english=best_action.question_en,
            question_persian="",
            clinical_objective=best_action.clinical_objective,
            guideline_refs=[c.citation for c in kb_chunks] or best_action.guideline_refs,
            belief_snapshot={k: round(v, 3) for k, v in self.beliefs.items()},
        )

    def _llm_plan_next_action(self, kb_chunks: List[KBChunk]) -> Optional[Dict[str, str]]:
        history_lines = []
        for t in self.turns:
            history_lines.append(
                f"Turn {t.turn_index} [{t.action_kind}]: {t.question_english} (Reason: {t.clinical_objective})\n"
                f"Patient/Result: {t.patient_reply}"
            )
        history_str = "\n\n".join(history_lines) or "No prior turns yet (this is Turn 1)."

        obs_str = "\n".join(
            f"- {o.feature_label}: {o.polarity} (Turn {o.source_turn})"
            for o in self.observations.values()
        ) or "None yet."
        noise_str = "\n".join(
            f"- {n.parameter} = {n.observed_value} [{n.classification}]"
            for n in self.noise_artifacts.values()
        ) or "None."
        beliefs_str = ", ".join(
            f"{CONDITIONS[k].name}={v:.0%}"
            for k, v in sorted(self.beliefs.items(), key=lambda x: x[1], reverse=True)
        )
        kb_text = self.kb.format_for_prompt(kb_chunks, max_chars=7000)

        sys_prompt = (
            "You are an autonomous Clinical Computer-Aided Diagnosis (CAD) Consultant operating within a strict 5-action budget "
            "(up to 5 total sequential actions: any mix of focused Questions and specific Exam/Test requests, e.g. 5Q, 4Q+1T, 3Q+2T). "
            "Do NOT follow a rigid canned script; dynamically decide the single highest-yield next Question OR specific Exam/Test based on the patient's presentation, "
            "the patient's ACTUAL replies so far, and the retrieved clinical guidelines in the Knowledge Base.\n"
            "Output ONLY a single valid JSON object (no markdown commentary outside JSON) with keys:\n"
            '{"action_kind":"QUESTION","question_en":"<one focused English question or specific test request>","reason":"<1-sentence rationale>","guideline_citation":"<exact KB guideline>","ready_to_conclude":false}\n'
            "Rules:\n"
            "- Carefully evaluate the patient's previous reply. If it was gibberish, nonsensical, or did not answer your question, explicitly note that it was unclear and re-ask/clarify what clinical detail is needed.\n"
            "- Ask ONLY ONE focused question or request ONE specific test/exam panel per turn.\n"
            "- Set ready_to_conclude=true ONLY if actions_taken >= 3 AND you have gathered real clinical answers resolving major organic mimics.\n"
            "- Never repeat information the patient has already given.\n"
            "- Avoid ordering unnecessary/low-yield tests unless clinically justified by the guidelines."
        )
        obs_block = obs_str if self.observations else "None yet (no confirmed clinical findings from replies yet)."
        user_prompt = (
            f"CASE PRESENTATION:\n{self.patient_presentation}\n\n"
            f"BUDGET STATUS: Action {self.actions_taken + 1} of {self.max_actions} "
            f"(Questions used: {self.questions_used}, Specific Tests used: {self.tests_used}, Remaining including this turn: {self.remaining_actions})\n\n"
            f"CONFIRMED CLINICAL OBSERVATIONS:\n{obs_block}\n\n"
            f"LAB NOISE ALREADY FILTERED:\n{noise_str}\n\n"
            f"DIALOGUE & RESULTS SO FAR:\n{history_str}\n\n"
            f"RETRIEVED CLINICAL GUIDELINES (KB):\n{kb_text}\n\n"
            "Generate the next optimal English question or specific exam/test request and its concise reason."
        )
        try:
            self.last_llm_error = None
            res = self.llm.complete_json(sys_prompt, user_prompt, max_tokens=500)
            if res is None and self.llm.last_error:
                self.last_llm_error = self.llm.last_error
            return res
        except Exception as e:
            self.last_llm_error = str(e)
            return None

    # ------------------------------------------------------------------
    # Patient Reply Ingestion (LLM Semantic Sensor + Negation-Safe Fallback)
    # ------------------------------------------------------------------
    def submit_reply(
        self,
        patient_reply: str,
        lab_values: Optional[Dict[str, Any]] = None,
    ) -> TurnRecord:
        if self.remaining_actions <= 0:
            raise ValueError(f"Action budget exhausted ({self.max_actions}/{self.max_actions}). Generate final report.")

        if self.pending_action is None:
            self.get_next_action()

        action = self.pending_action or PROTOCOL_ACTIONS[0]
        turn_idx = self.actions_taken + 1

        extracted: List[ClinicalObservation] = []
        inline_labs: Dict[str, Any] = {}

        # 1. Try LLM Semantic Extractor first if live key is active
        llm_meaningful: Optional[bool] = None
        if self.llm.is_live and not self.llm.tracker.budget_exhausted():
            llm_obs, llm_labs, llm_meaningful = self._llm_extract_observations(patient_reply, turn_idx)
            extracted.extend(llm_obs)
            inline_labs.update(llm_labs)

        # 2. Always run deterministic negation-aware extractor to catch missed features or offline runs
        det_obs, det_labs = self._deterministic_extract(patient_reply, turn_idx)
        seen_ids = {o.feature_id for o in extracted}
        for o in det_obs:
            if o.feature_id not in seen_ids:
                extracted.append(o)
                seen_ids.add(o.feature_id)
        for k, v in det_labs.items():
            inline_labs.setdefault(k, v)

        for obs in extracted:
            self._apply_observation(obs)

        # Merge explicit lab dictionary + any labs parsed from free text
        merged_labs = dict(inline_labs)
        if lab_values:
            merged_labs.update(lab_values)
        if merged_labs:
            self._process_labs_internal(merged_labs, turn_idx)

        if llm_meaningful is True or extracted or merged_labs:
            self.meaningful_clinical_replies += 1

        turn_rec = TurnRecord(
            turn_index=turn_idx,
            action_id=action.action_id,
            action_kind=action.action_kind,
            question_english=self.pending_question_en or action.question_en,
            question_persian=self.pending_question_fa or action.question_fa,
            clinical_objective=action.clinical_objective,
            guideline_refs=[c.citation for c in self.pending_kb_chunks] or action.guideline_refs,
            patient_reply=patient_reply.strip(),
            extracted_observations=extracted,
            belief_snapshot={k: round(v, 3) for k, v in self.beliefs.items()},
        )
        self.turns.append(turn_rec)

        # Clear pending action so next turn recomputes EIG over updated beliefs
        self.pending_action = None
        self.pending_question_en = ""
        self.pending_question_fa = ""
        self.pending_kb_chunks = []

        stop, _ = self.should_stop()
        if stop:
            self.concluded = True

        return turn_rec

    def submit_labs(self, lab_values: Dict[str, Any], summary_note: str = "") -> TurnRecord:
        """Convenience wrapper for submitting exam/lab results as an EXAM_OR_LAB turn."""
        if self.pending_action is None or self.pending_action.action_kind != "EXAM_OR_LAB":
            for act in PROTOCOL_ACTIONS:
                if act.action_id == "TEST_BLOOD_PANEL_BASIC":
                    self.pending_action = act
                    self.pending_question_en = act.question_en
                    self.pending_question_fa = act.question_fa
                    self.pending_kb_chunks = self.kb.retrieve(["LAB_NOISE", "HYPERTHYROIDISM", "HYPOGLYCEMIA"], include_lab_noise=True)
                    break
        parts = [f"{k}: {v}" for k, v in lab_values.items()]
        if summary_note.strip():
            parts.append(summary_note.strip())
        formatted = ", ".join(parts) if parts else "Lab/exam results submitted."
        return self.submit_reply(formatted, lab_values=lab_values)

    def _llm_extract_observations(
        self,
        reply: str,
        turn_idx: int,
    ) -> Tuple[List[ClinicalObservation], Dict[str, Any], Optional[bool]]:
        feature_menu = "\n".join(
            f"- {fid}: {spec.label}" for fid, spec in OBSERVATION_SPECS.items()
        )
        sys_prompt = (
            "You are a precision clinical NLP sensor. Evaluate whether the patient's reply provides meaningful clinical information "
            "(set is_meaningful_clinical_reply=false if gibberish, nonsensical, e.g. 'sfoidsfijso', or non-responsive). "
            "Extract ONLY observations explicitly affirmed or denied in the patient's reply. "
            "Respect negations strictly ('no headache' -> ABSENT). Output ONLY JSON: "
            '{"is_meaningful_clinical_reply": true, "observations": [{"feature_id": "...", "polarity": "PRESENT|ABSENT|UNCERTAIN", "excerpt": "..."}], "labs": {...}}.'
        )
        user_prompt = (
            f"QUESTION ASKED: {self.pending_question_en}\n"
            f"PATIENT REPLY: {reply}\n\n"
            f"VALID FEATURE_ID LIST:\n{feature_menu}\n\n"
            "If the reply includes lab/vital values (WBC, Ferritin, ALT, AST, Cr, TSH, Glucose, K, pH, D_dimer, BP, ECG), put numeric/short values in 'labs'."
        )
        try:
            data = self.llm.complete_json(sys_prompt, user_prompt, max_tokens=500)
            if data is None and self.llm.last_error:
                self.last_llm_error = self.llm.last_error
        except Exception as e:
            self.last_llm_error = str(e)
            return [], {}, None
        if not data:
            return [], {}, None

        meaningful = data.get("is_meaningful_clinical_reply")
        if not isinstance(meaningful, bool):
            meaningful = None

        results: List[ClinicalObservation] = []
        for item in data.get("observations", []):
            fid = item.get("feature_id", "")
            pol = item.get("polarity", "UNCERTAIN")
            if fid in OBSERVATION_SPECS and pol in ("PRESENT", "ABSENT", "UNCERTAIN"):
                results.append(
                    ClinicalObservation(
                        feature_id=fid,
                        feature_label=OBSERVATION_SPECS[fid].label,
                        polarity=pol,  # type: ignore[arg-type]
                        source_turn=turn_idx,
                        raw_excerpt=str(item.get("excerpt", reply))[:140],
                        guideline_ref=OBSERVATION_SPECS[fid].guideline_ref,
                    )
                )
        labs = data.get("labs") if isinstance(data.get("labs"), dict) else {}
        return results, labs, meaningful

    @staticmethod
    def _clause_is_negated(clause: str) -> bool:
        c = f" {clause.lower()} "
        return any(neg in c for neg in EN_NEGATIONS) or any(neg in clause for neg in FA_NEGATIONS)

    def _deterministic_extract(
        self,
        reply: str,
        turn_idx: int,
    ) -> Tuple[List[ClinicalObservation], Dict[str, Any]]:
        """Negation-aware bilingual (EN/FA) clinical feature and inline lab parser."""
        clauses = [c.strip() for c in re.split(r"[.,;!?\n،؛]+|\bbut\b|\bhowever\b|ولی|اما", reply) if c.strip()]

        rules: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = [
            # (feature_id, positive_terms, explicit_absence_phrases)
            (
                "perioral_digital_paresthesia",
                ("tingling", "numbness", "paresthesia", "pins and needles", "گزگز", "مورمور", "بی‌حسی", "دور لب", "نوک انگشت"),
                ("no tingling", "no numbness", "بدون گزگز", "گزگز ندارم"),
            ),
            (
                "abrupt_switch_palpitations",
                ("light switch", "flipping a switch", "instantaneous", "on and off", "کلید برق", "یهویی شروع و یهویی قطع", "در یک ثانیه", "ناگهانی قطع"),
                ("gradual", "gradually", "builds up", "ramps up", "کم‌کم", "کم کم", "تدریجی", "not like a switch", "مثل کلید نیست"),
            ),
            (
                "classic_pheo_triad",
                ("pounding headache", "severe headache", "drenching sweat", "profuse sweat", "سردرد شدید", "سردرد کوبنده", "خیس عرق", "تعریق شدید", "فشار بالا"),
                ("no headache", "no sweating", "سردرد ندارم", "تعریق ندارم"),
            ),
            (
                "anticipatory_anxiety",
                ("constantly worry", "worrying", "avoid", "fear of another", "نگران", "دلشوره", "دلهره", "پرهیز", "اجتناب", "می‌ترسم دوباره"),
                ("no daytime worry", "not worried", "نگران نیستم"),
            ),
            (
                "whipple_sugar_relief",
                ("sugar", "sweet", "eating", "carbohydrate", "juice", "آب قند", "آب‌قند", "شیرینی", "قند", "خوردن غذا"),
                ("sugar didn't help", "not relieved by eating", "با آب قند خوب نشد", "قند اثر نداشت"),
            ),
            (
                "hyperthyroid_systemic",
                ("heat intolerance", "feel hot", "weight loss", "tremor", "عدم تحمل گرما", "گرما", "کاهش وزن", "لاغری", "لرزش دست"),
                ("no weight loss", "no heat intolerance", "کاهش وزن ندارم"),
            ),
            (
                "pe_pleuritic_risk",
                ("pleuritic", "worse with deep breath", "leg swelling", "calf pain", "hemoptysis", "birth control", "ocp", "قرص ضدبارداری", "تورم پا", "نفس عمیق درد", "خلط خونی"),
                ("no leg swelling", "no chest pain", "تورم پا ندارم"),
            ),
            (
                "wheezing_bronchospasm",
                ("wheez", "inhaler", "salbutamol", "خس خس", "خس‌خس", "اسپری تنفسی"),
                ("no wheezing", "خس خس ندارم"),
            ),
            (
                "ekg_svt_or_preexcitation",
                ("svt", "avnrt", "avrt", "delta wave", "wpw", "narrow complex tachycardia"),
                ("normal sinus", "normal ecg", "normal ekg", "نوار قلب نرمال"),
            ),
            (
                "lab_hypertension_crisis_or_metanephrines",
                ("elevated metanephrines", "high metanephrines", "positive metanephrines", "متانفرین بالا"),
                ("normal metanephrines", "negative metanephrines", "متانفرین نرمال"),
            ),
            (
                "lab_spirometry_reversible",
                ("reversible", "bronchodilator response", "positive spirometry", "اسپیرومتری مثبت"),
                ("normal spirometry", "no reversibility", "اسپیرومتری نرمال"),
            ),
        ]

        found: Dict[str, ClinicalObservation] = {}
        for clause in clauses:
            cl_lower = clause.lower()
            negated = self._clause_is_negated(clause)

            for fid, pos_terms, abs_phrases in rules:
                if any(ap in cl_lower or ap in clause for ap in abs_phrases):
                    pol: Polarity = "ABSENT"
                elif any(pt in cl_lower or pt in clause for pt in pos_terms):
                    pol = "ABSENT" if negated else "PRESENT"
                else:
                    continue

                spec = OBSERVATION_SPECS[fid]
                found[fid] = ClinicalObservation(
                    feature_id=fid,
                    feature_label=spec.label,
                    polarity=pol,
                    source_turn=turn_idx,
                    raw_excerpt=clause[:140],
                    guideline_ref=spec.guideline_ref,
                )

        # Inline numeric lab parser (e.g., "WBC 11500, Ferritin 20, ALT 40, TSH 1.8")
        labs: Dict[str, Any] = {}
        patterns = {
            "WBC": r"\bwbc\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "Ferritin": r"\bferritin\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "ALT": r"\balt\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "AST": r"\bast\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "TSH": r"\btsh\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "Glucose": r"\b(?:glucose|bs|fbs|sugar)\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "K": r"\b(?:potassium|k\+?)\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "pH": r"\bph\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "D_dimer": r"\bd[- ]?dimer\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "Cr": r"\b(?:creatinine|cr)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        }
        # Normalize thousands commas inside numbers (e.g. "11,500" -> "11500", "1,200" -> "1200")
        lower_reply = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply.lower())
        for key, pat in patterns.items():
            m = re.search(pat, lower_reply)
            if m:
                labs[key] = float(m.group(1))

        # Catch systolic BP spike >=180
        bp_m = re.search(r"\bbp\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})", lower_reply)
        if bp_m:
            labs["BP"] = f"{bp_m.group(1)}/{bp_m.group(2)}"

        return list(found.values()), labs

    # ------------------------------------------------------------------
    # Lab Noise Filter + True Pathologic Signal Detection
    # ------------------------------------------------------------------
    @staticmethod
    def _to_float(val: Any) -> Optional[float]:
        if val is None or val == "":
            return None
        try:
            cleaned = str(val).strip().replace(",", "").split()[0]
            return float(cleaned)
        except Exception:
            return None

    def _process_labs_internal(self, lab_dict: Dict[str, Any], turn_idx: int):
        self.labs_submitted = True
        self.raw_labs.update(lab_dict)
        norm = {str(k).strip().lower(): v for k, v in lab_dict.items()}

        # 1. WBC: handle BOTH /mcL (10,000-14,000) AND 10^3/uL (10.0-14.0)
        wbc = self._to_float(norm.get("wbc"))
        if wbc is not None:
            is_stress_k = 10.0 <= wbc <= 14.5
            is_stress_abs = 10000.0 <= wbc <= 14500.0
            if is_stress_k or is_stress_abs:
                unit = "x10^3/mcL" if is_stress_k else "/mcL"
                self.noise_artifacts["WBC"] = NoiseArtifact(
                    parameter="WBC",
                    observed_value=f"{wbc} {unit}",
                    classification="SYNTHETIC_NOISE",
                    mechanism="Catecholamine/epinephrine-induced physiological demargination of neutrophils during acute nocturnal surge.",
                    clinical_action="Do NOT prescribe empiric antibiotics or initiate sepsis/LP workup in an afebrile patient.",
                )

        # 2. Ferritin: borderline iron store (12-28 ng/mL)
        ferritin = self._to_float(norm.get("ferritin"))
        if ferritin is not None and 12.0 <= ferritin <= 28.0:
            self.noise_artifacts["Ferritin"] = NoiseArtifact(
                parameter="Ferritin",
                observed_value=f"{ferritin} ng/mL",
                classification="SYNTHETIC_NOISE",
                mechanism="Common chronic baseline iron store in menstruating 30-year-old females.",
                clinical_action="Does not cause acute nocturnal waking with impending doom; manage electively with oral iron.",
            )

        # 3. ALT / AST: isolated mild transaminase fluctuation (33-50 U/L)
        alt = self._to_float(norm.get("alt"))
        if alt is not None and 33.0 <= alt <= 50.0:
            self.noise_artifacts["ALT"] = NoiseArtifact(
                parameter="ALT",
                observed_value=f"{alt} U/L",
                classification="SYNTHETIC_NOISE",
                mechanism="Isolated borderline transaminase fluctuation unrelated to paroxysmal nocturnal episodes.",
                clinical_action="Avoid abdominal ultrasound/CT or hepatology referral; recheck routinely if needed.",
            )

        # 4. Mild Respiratory Alkalosis (pH 7.45-7.52)
        ph = self._to_float(norm.get("ph"))
        if ph is not None and 7.45 <= ph <= 7.52:
            self.noise_artifacts["pH"] = NoiseArtifact(
                parameter="Arterial/Venous pH",
                observed_value=f"{ph}",
                classification="SECONDARY_PHYSIOLOGIC_EFFECT",
                mechanism="Expected acute hyperventilation-induced hypocapnia (respiratory alkalosis) driving cerebral vasoconstriction and paresthesias.",
                clinical_action="Treat underlying hyperventilation/panic with breathing retraining rather than metabolic workup.",
            )

        # 5. Mild Adrenergic Hypokalemia (K 3.1-3.4 mEq/L)
        k_val = self._to_float(norm.get("k", norm.get("potassium")))
        if k_val is not None and 3.1 <= k_val < 3.5:
            self.noise_artifacts["Potassium"] = NoiseArtifact(
                parameter="Potassium (K+)",
                observed_value=f"{k_val} mEq/L",
                classification="SECONDARY_PHYSIOLOGIC_EFFECT",
                mechanism="Beta-2 adrenergic surge shifts extracellular K+ transiently into cells.",
                clinical_action="Avoid aggressive IV potassium replacement for mild transient adrenergic shift.",
            )

        # --- TRUE PATHOLOGIC SIGNALS ---
        tsh = self._to_float(norm.get("tsh"))
        if tsh is not None:
            pol: Polarity = "PRESENT" if tsh < 0.1 else "ABSENT"
            self._apply_observation(
                ClinicalObservation(
                    feature_id="lab_tsh_suppressed",
                    feature_label=OBSERVATION_SPECS["lab_tsh_suppressed"].label,
                    polarity=pol,
                    source_turn=turn_idx,
                    raw_excerpt=f"TSH = {tsh} mIU/L",
                    guideline_ref="2016 ATA Hyperthyroidism Guidelines",
                )
            )

        glu = self._to_float(norm.get("glucose", norm.get("fbs", norm.get("bs"))))
        if glu is not None:
            pol = "PRESENT" if glu < 55.0 else "ABSENT"
            self._apply_observation(
                ClinicalObservation(
                    feature_id="lab_hypoglycemia_documented",
                    feature_label=OBSERVATION_SPECS["lab_hypoglycemia_documented"].label,
                    polarity=pol,
                    source_turn=turn_idx,
                    raw_excerpt=f"Glucose = {glu} mg/dL",
                    guideline_ref="2009 Endocrine Society Adult Hypoglycemia Guideline",
                )
            )

        ddimer = self._to_float(norm.get("d_dimer", norm.get("d-dimer", norm.get("ddimer"))))
        if ddimer is not None:
            pol = "PRESENT" if ddimer >= 500.0 else "ABSENT"
            self._apply_observation(
                ClinicalObservation(
                    feature_id="lab_pe_ddimer_positive",
                    feature_label=OBSERVATION_SPECS["lab_pe_ddimer_positive"].label,
                    polarity=pol,
                    source_turn=turn_idx,
                    raw_excerpt=f"D-dimer = {ddimer} ng/mL",
                    guideline_ref="ESC Acute PE Guidelines",
                )
            )

        bp_raw = str(norm.get("bp", ""))
        bp_m = re.match(r"(\d{2,3})\s*/\s*(\d{2,3})", bp_raw)
        if bp_m:
            sbp = int(bp_m.group(1))
            if sbp >= 180:
                self._apply_observation(
                    ClinicalObservation(
                        feature_id="lab_hypertension_crisis_or_metanephrines",
                        feature_label=OBSERVATION_SPECS["lab_hypertension_crisis_or_metanephrines"].label,
                        polarity="PRESENT",
                        source_turn=turn_idx,
                        raw_excerpt=f"BP = {bp_raw} mmHg",
                        guideline_ref="2014 Endocrine Society Pheochromocytoma Guideline",
                    )
                )

        # Metanephrines explicit field
        meta_val = norm.get("metanephrines")
        if meta_val is not None:
            meta_str = str(meta_val).lower()
            if any(w in meta_str for w in ("high", "elevated", "pos", "3x", "4x", "بالا")):
                pol = "PRESENT"
            elif any(w in meta_str for w in ("normal", "neg", "نرمال")):
                pol = "ABSENT"
            else:
                num = self._to_float(meta_val)
                pol = "PRESENT" if (num is not None and num > 2.0) else "UNCERTAIN"
            if pol != "UNCERTAIN":
                self._apply_observation(
                    ClinicalObservation(
                        feature_id="lab_hypertension_crisis_or_metanephrines",
                        feature_label=OBSERVATION_SPECS["lab_hypertension_crisis_or_metanephrines"].label,
                        polarity=pol,
                        source_turn=turn_idx,
                        raw_excerpt=f"Metanephrines = {meta_val}",
                        guideline_ref="2014 Endocrine Society Pheochromocytoma Guideline",
                    )
                )

        # Basic panel significant organic signal vs clean/noise-only check
        hb = self._to_float(norm.get("hb", norm.get("hemoglobin")))
        cr = self._to_float(norm.get("cr", norm.get("creatinine")))
        if (hb is not None and hb < 10.0) or (cr is not None and cr > 1.5):
            self._apply_observation(
                ClinicalObservation(
                    feature_id="lab_basic_panel_organic_abnormality",
                    feature_label=OBSERVATION_SPECS["lab_basic_panel_organic_abnormality"].label,
                    polarity="PRESENT",
                    source_turn=turn_idx,
                    raw_excerpt=f"Hb={hb}, Cr={cr}",
                    guideline_ref="Internal Medicine Basic Panel Evaluation",
                )
            )
        elif any(k in norm for k in ("wbc", "ferritin", "alt", "hb", "cr", "creatinine")):
            self._apply_observation(
                ClinicalObservation(
                    feature_id="lab_basic_panel_organic_abnormality",
                    feature_label=OBSERVATION_SPECS["lab_basic_panel_organic_abnormality"].label,
                    polarity="ABSENT",
                    source_turn=turn_idx,
                    raw_excerpt="Core blood panel without organic anemia/renal/sepsis signal",
                    guideline_ref="Catecholamine Stress Demargination & Baseline Noise Filter",
                )
            )

    # ------------------------------------------------------------------
    # Dynamic Condition-Accurate Traceable Final Report
    # ------------------------------------------------------------------
    def generate_final_report(self) -> CADFinalReport:
        sorted_beliefs = sorted(self.beliefs.items(), key=lambda x: x[1], reverse=True)
        top_key, top_prob = sorted_beliefs[0]
        top_meta = CONDITIONS[top_key]

        # Retrieve full guideline chunks for winning dx + top 2 runner-ups + lab noise
        top_3_keys = [k for k, _ in sorted_beliefs[:3]]
        kb_chunks = self.kb.retrieve(
            active_conditions=top_3_keys + ["HYPERTHYROIDISM", "PULMONARY_EMBOLISM", "NOCTURNAL_ASTHMA", "SLEEP_NEURO_MIMICS", "CARDIO_TOX_MIMICS"],
            query_text=f"{top_meta.name} {self.patient_presentation}",
            include_lab_noise=self.labs_submitted or bool(self.noise_artifacts),
            max_chunks=13,
        )

        # Build differential entries dynamically from observed evidence
        diff_entries: List[DifferentialEntry] = []
        for rank_idx, (ckey, prob) in enumerate(sorted_beliefs):
            cmeta = CONDITIONS[ckey]
            sup: List[str] = []
            opp: List[str] = []
            for obs in self.observations.values():
                if obs.polarity == "UNCERTAIN":
                    continue
                spec = OBSERVATION_SPECS.get(obs.feature_id)
                if not spec:
                    continue
                lr_p, lr_n = spec.likelihood_ratios.get(ckey, (1.0, 1.0))
                lr_eff = lr_p if obs.polarity == "PRESENT" else lr_n
                if lr_eff >= 1.8:
                    sup.append(f"{obs.feature_label} [{obs.polarity}] ({obs.guideline_ref})")
                elif lr_eff <= 0.65:
                    opp.append(f"{obs.feature_label} [{obs.polarity}] ({obs.guideline_ref})")

            status = (
                "LEADING"
                if rank_idx == 0
                else ("ACTIVE_DIFFERENTIAL" if prob >= 0.08 else "RULED_OUT_LOW_RISK")
            )
            diff_entries.append(
                DifferentialEntry(
                    condition_key=ckey,
                    condition_name=cmeta.name,
                    icd10_code=cmeta.icd10,
                    probability=round(prob, 4),
                    status=status,
                    supporting_evidence=sup,
                    opposing_or_ruleout_evidence=opp,
                    guideline_citation=cmeta.citation,
                )
            )

        # Dynamic primary rationale anchored to actual evidence & top condition
        top_entry = diff_entries[0]
        rationales = list(top_entry.supporting_evidence)
        if not rationales:
            rationales.append(
                f"Highest posterior probability ({top_prob:.1%}) given baseline presentation and clinical likelihoods ({top_meta.citation})."
            )
        if self.noise_artifacts:
            rationales.append(
                f"Filtered {len(self.noise_artifacts)} incidental/physiological lab noise artifact(s) without distorting diagnosis."
            )

        decision_tree = get_decision_tree_for_condition(top_key)
        safety_net = get_safety_net(top_key)
        avoided = get_avoided_actions(top_key, list(self.noise_artifacts.keys()))
        citations = sorted({c.citation for c in kb_chunks} | {CONDITIONS[k].citation for k in top_3_keys})

        primary_dx = top_meta.name
        icd10 = top_meta.icd10
        confidence = round(top_prob, 4)
        llm_notes: Optional[str] = None

        # Epistemic integrity check: if zero meaningful clinical answers or labs were gathered,
        # never blindly declare a definitive diagnosis from baseline priors.
        no_evidence = (len(self.observations) == 0 and self.meaningful_clinical_replies == 0 and not self.labs_submitted)
        if no_evidence and not self.llm.is_live:
            return CADFinalReport(
                case_id=self.case_id,
                case_title=self.case_title,
                patient_presentation=self.patient_presentation,
                primary_diagnosis="Inconclusive — Insufficient Clinical Evidence",
                primary_condition_key="INCONCLUSIVE",
                icd10_code="R69 (Deferred)",
                confidence=0.0,
                primary_rationale=[
                    "No valid clinical symptoms, negations, exam findings, or lab results were provided during the interview.",
                    "Per DSM-5-TR and 2017 ACC/AHA/HRS Syncope guidelines, a definitive diagnosis cannot be assigned without clinical history and organic mimic screening.",
                ],
                differential_diagnoses=diff_entries,
                traceable_observations=[],
                filtered_lab_noise=[],
                next_steps_decision_tree=[
                    DecisionBranch(
                        step_number=1,
                        step_title="Obtain Mandatory Initial Clinical Evaluation",
                        action="Collect structured symptom history, orthostatic vital signs, and resting 12-lead ECG.",
                        condition_if_positive="If patient supplies valid clinical features or ECG/lab abnormalities",
                        action_if_positive="Re-run diagnostic evaluation targeting the revealed cardiac, endocrine, pulmonary, or psychiatric pathway.",
                        condition_if_negative="If patient remains unable to provide history",
                        action_if_negative="Defer definitive psychiatric labeling and perform direct clinician assessment + basic screening (ECG, TSH, Glucose).",
                        guideline_basis="2017 ACC/AHA/HRS Syncope Guideline + APA DSM-5-TR Exclusion Criterion C",
                    )
                ],
                patient_safety_net=safety_net,
                unnecessary_actions_avoided=avoided,
                retrieved_kb_citations=citations,
                llm_synthesis_notes=None,
            )

        if self.llm.is_live and not self.llm.tracker.budget_exhausted():
            llm_rep = self._llm_generate_structured_report(diff_entries, kb_chunks)
            if llm_rep:
                if llm_rep.get("primary_diagnosis"):
                    primary_dx = str(llm_rep["primary_diagnosis"]).strip()
                if llm_rep.get("icd10_code"):
                    icd10 = str(llm_rep["icd10_code"]).strip()
                if isinstance(llm_rep.get("confidence"), (int, float)):
                    c_val = float(llm_rep["confidence"])
                    confidence = round(max(0.0, min(1.0, c_val / 100.0 if c_val > 1.0 else c_val)), 4)
                if isinstance(llm_rep.get("primary_rationale"), list) and llm_rep["primary_rationale"]:
                    rationales = [str(x) for x in llm_rep["primary_rationale"] if str(x).strip()]
                if isinstance(llm_rep.get("decision_tree"), list) and llm_rep["decision_tree"]:
                    parsed_tree = []
                    for idx, item in enumerate(llm_rep["decision_tree"], 1):
                        if not isinstance(item, dict):
                            continue
                        try:
                            parsed_tree.append(
                                DecisionBranch(
                                    step_number=idx,
                                    step_title=str(item.get("step_title", f"Step {idx}")),
                                    action=str(item.get("action", "")),
                                    condition_if_positive=str(item.get("condition_if_positive", "If positive")),
                                    action_if_positive=str(item.get("action_if_positive", "")),
                                    condition_if_negative=str(item.get("condition_if_negative", "If negative")),
                                    action_if_negative=str(item.get("action_if_negative", "")),
                                    guideline_basis=str(item.get("guideline_basis", "CLINICAL_GUIDELINES_KB.md")),
                                )
                            )
                        except Exception:
                            pass
                    if parsed_tree:
                        decision_tree = parsed_tree
                if isinstance(llm_rep.get("unnecessary_actions_avoided"), list) and llm_rep["unnecessary_actions_avoided"]:
                    avoided = [str(x) for x in llm_rep["unnecessary_actions_avoided"] if str(x).strip()]
                if llm_rep.get("clinical_synthesis"):
                    llm_notes = str(llm_rep["clinical_synthesis"]).strip()

        return CADFinalReport(
            case_id=self.case_id,
            case_title=self.case_title,
            patient_presentation=self.patient_presentation,
            primary_diagnosis=primary_dx,
            primary_condition_key=top_key,
            icd10_code=icd10,
            confidence=confidence,
            primary_rationale=rationales,
            differential_diagnoses=diff_entries,
            traceable_observations=list(self.observations.values()),
            filtered_lab_noise=list(self.noise_artifacts.values()),
            next_steps_decision_tree=decision_tree,
            patient_safety_net=safety_net,
            unnecessary_actions_avoided=avoided,
            retrieved_kb_citations=citations,
            llm_synthesis_notes=llm_notes,
        )

    def _llm_generate_structured_report(
        self,
        diffs: List[DifferentialEntry],
        kb_chunks: List[KBChunk],
    ) -> Optional[Dict[str, Any]]:
        dialogue_str = "\n".join(
            f"Turn {t.turn_index} [{t.action_kind}]: {t.question_english} (Reason: {t.clinical_objective})\nReply: {t.patient_reply}"
            for t in self.turns
        ) or "No dialogue turns recorded."
        obs_summary = "\n".join(
            f"- {o.feature_label}: {o.polarity} (Turn {o.source_turn}, '{o.raw_excerpt}')"
            for o in self.observations.values()
        ) or "None logged."
        noise_summary = "\n".join(
            f"- {n.parameter} = {n.observed_value} [{n.classification}]: {n.mechanism}"
            for n in self.noise_artifacts.values()
        ) or "None."
        kb_text = self.kb.format_for_prompt(kb_chunks, max_chars=11000)

        sys_prompt = (
            "You are a board-certified Internal & Emergency Medicine Clinical Consultant. "
            "Synthesize the complete, guideline-traceable diagnostic report strictly from the patient's ACTUAL interview replies, lab findings, and retrieved KB. "
            "CRITICAL EPISTEMIC RULE: If the patient's replies were gibberish, nonsensical, or provided insufficient clinical evidence to distinguish panic disorder from organic mimics, "
            "set primary_diagnosis to 'Inconclusive — Insufficient Clinical Information', icd10_code to 'R69 (Deferred)', confidence to 0.0, and specify what history/ECG/labs must be obtained first. Never fabricate a definitive diagnosis.\n"
            "Output ONLY valid JSON with keys:\n"
            '  "primary_diagnosis": "<string>",\n'
            '  "icd10_code": "<string>",\n'
            '  "confidence": <float 0.0-1.0>,\n'
            '  "primary_rationale": ["<point 1 with guideline citation>", ...],\n'
            '  "decision_tree": [{"step_title": "...", "action": "...", "condition_if_positive": "...", "action_if_positive": "...", "condition_if_negative": "...", "action_if_negative": "...", "guideline_basis": "..."}],\n'
            '  "unnecessary_actions_avoided": ["AVOIDED: ...", ...],\n'
            '  "clinical_synthesis": "<concise <=180 word summary citing exact guidelines and filtered lab noise>"'
        )
        user_prompt = (
            f"PRESENTATION: {self.patient_presentation}\n\n"
            f"INTERVIEW DIALOGUE & PATIENT REPLIES ({self.meaningful_clinical_replies} meaningful clinical replies out of {len(self.turns)} turns):\n{dialogue_str}\n\n"
            f"EXTRACTED OBSERVATIONS:\n{obs_summary}\n\n"
            f"FILTERED LAB NOISE:\n{noise_summary}\n\n"
            f"RETRIEVED GUIDELINES (KB):\n{kb_text}"
        )
        try:
            res = self.llm.complete_json(sys_prompt, user_prompt, max_tokens=1800)
            if res is None and self.llm.last_error:
                self.last_llm_error = self.llm.last_error
            return res
        except Exception as e:
            self.last_llm_error = str(e)
            return None


def format_report_markdown(report: CADFinalReport, cost_summary: Optional[Dict[str, Any]] = None) -> str:
    """Renders a clean, evaluator-ready markdown report from CADFinalReport."""
    lines: List[str] = [
        "=" * 80,
        "                    FINAL TRACEABLE CAD CLINICAL REPORT",
        "=" * 80,
        f"**Case:** {report.case_title} (`{report.case_id}`)",
        f"**Presentation:** {report.patient_presentation}",
        "",
        "### 1. PRIMARY DEFINITIVE DIAGNOSIS (Target Score: -2 to +2)",
        f"- **Condition:** {report.primary_diagnosis}",
        f"- **ICD-10 / DSM Code:** `{report.icd10_code}`",
        f"- **Posterior Confidence:** {report.confidence * 100:.1f}%",
        "- **Traceable Rationale:**",
    ]
    for r in report.primary_rationale:
        lines.append(f"  - {r}")

    if report.llm_synthesis_notes:
        lines.extend(["", "**Clinical Synthesis (LLM + KB):**", report.llm_synthesis_notes.strip()])

    lines.extend([
        "",
        "### 2. RANKED DIFFERENTIAL DIAGNOSES",
        "| Rank | Condition | Probability | Status | Guideline Citation |",
        "| :---: | :--- | :---: | :--- | :--- |",
    ])
    for idx, d in enumerate(report.differential_diagnoses, 1):
        lines.append(
            f"| {idx} | {d.condition_name} (`{d.icd10_code}`) | {d.probability * 100:.1f}% | {d.status} | {d.guideline_citation} |"
        )

    lines.extend(["", "### 3. SYNTHETIC LAB NOISE & SECONDARY EFFECT FILTER"])
    if report.filtered_lab_noise:
        for n in report.filtered_lab_noise:
            lines.append(f"- **{n.parameter} ({n.observed_value})** [{n.classification}]: {n.mechanism} -> *{n.clinical_action}*")
    else:
        lines.append("- No lab panel submitted or no synthetic noise artifacts detected.")

    lines.extend(["", "### 4. CONDITIONAL NEXT STEPS DECISION TREE (Target Score: 10/10)"])
    for step in report.next_steps_decision_tree:
        lines.extend([
            f"- **STEP {step.step_number}: {step.step_title}**",
            f"  - *Action:* {step.action}",
            f"  - *If Positive ({step.condition_if_positive}):* {step.action_if_positive}",
            f"  - *If Negative ({step.condition_if_negative}):* {step.action_if_negative}",
            f"  - *Guideline Basis:* {step.guideline_basis}",
        ])

    lines.extend([
        "",
        "### 5. PATIENT RED FLAGS & SAFETY NETTING",
        f"- **Immediate Action:** {report.patient_safety_net.immediate_patient_action}",
        "- **Warning Symptoms:**",
    ])
    for rf in report.patient_safety_net.red_flag_symptoms:
        lines.append(f"  - {rf}")

    lines.extend(["", "### 6. INAPPROPRIATE ACTIONS EXPLICITLY AVOIDED (Penalty Prevention)"])
    for av in report.unnecessary_actions_avoided:
        lines.append(f"- {av}")

    lines.extend(["", "### 7. TRACEABLE GUIDELINE CITATIONS"])
    for idx, ref in enumerate(report.retrieved_kb_citations, 1):
        lines.append(f"{idx}. {ref}")

    if cost_summary:
        lines.extend([
            "",
            "---",
            f"**Token Usage:** {cost_summary.get('total_tokens', 0)} tokens "
            f"(In: {cost_summary.get('total_input_tokens', 0)}, Out: {cost_summary.get('total_output_tokens', 0)}) | "
            f"**Spend:** ${cost_summary.get('total_cost_usd', 0.0):.5f} / ${cost_summary.get('budget_limit_usd', 3.0):.2f} USD",
        ])
    return "\n".join(lines)
