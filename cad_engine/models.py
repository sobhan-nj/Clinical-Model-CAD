"""
Clean Pydantic v2 data schemas for the Traceable Clinical World Model CAD Engine.
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


Polarity = Literal["PRESENT", "ABSENT", "UNCERTAIN"]
ActionKind = Literal["QUESTION", "EXAM_OR_LAB"]
BudgetMode = Literal["ADAPTIVE_5", "QUESTIONS_5", "QUESTION_AND_LABS"]


class KBChunk(BaseModel):
    chunk_id: str
    title: str
    condition_key: str
    keywords: List[str] = Field(default_factory=list)
    citation: str
    content: str


class ClinicalObservation(BaseModel):
    feature_id: str
    feature_label: str
    polarity: Polarity
    source_turn: int
    raw_excerpt: str
    guideline_ref: str


class NoiseArtifact(BaseModel):
    parameter: str
    observed_value: str
    classification: Literal["SYNTHETIC_NOISE", "SECONDARY_PHYSIOLOGIC_EFFECT"]
    mechanism: str
    clinical_action: str


class TurnRecord(BaseModel):
    turn_index: int
    action_id: str
    action_kind: ActionKind
    question_english: str
    question_persian: str = ""
    clinical_objective: str
    guideline_refs: List[str] = Field(default_factory=list)
    patient_reply: Optional[str] = None
    extracted_observations: List[ClinicalObservation] = Field(default_factory=list)
    belief_snapshot: Dict[str, float] = Field(default_factory=dict)


class DifferentialEntry(BaseModel):
    condition_key: str
    condition_name: str
    icd10_code: str
    probability: float
    status: Literal["LEADING", "ACTIVE_DIFFERENTIAL", "RULED_OUT_LOW_RISK"]
    supporting_evidence: List[str] = Field(default_factory=list)
    opposing_or_ruleout_evidence: List[str] = Field(default_factory=list)
    guideline_citation: str


class DecisionBranch(BaseModel):
    step_number: int
    step_title: str
    action: str
    condition_if_positive: str
    action_if_positive: str
    condition_if_negative: str
    action_if_negative: str
    guideline_basis: str


class SafetyNetInstructions(BaseModel):
    red_flag_symptoms: List[str]
    immediate_patient_action: str
    emergency_contact: str


class CADFinalReport(BaseModel):
    case_id: str
    case_title: str
    patient_presentation: str
    primary_diagnosis: str
    primary_condition_key: str
    icd10_code: str
    confidence: float
    primary_rationale: List[str]
    differential_diagnoses: List[DifferentialEntry]
    traceable_observations: List[ClinicalObservation]
    filtered_lab_noise: List[NoiseArtifact]
    next_steps_decision_tree: List[DecisionBranch]
    patient_safety_net: SafetyNetInstructions
    unnecessary_actions_avoided: List[str]
    retrieved_kb_citations: List[str]
    llm_synthesis_notes: Optional[str] = None
