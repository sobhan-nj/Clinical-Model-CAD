"""
Data models for the Traceable CAD System.
"""

from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field


class InteractionTurn(BaseModel):
    turn_index: int
    action_type: Literal["QUESTION", "BLOOD_TEST"]
    prompt_persian: str
    prompt_english: str
    patient_response: str
    clinical_intent: str


class EvidenceItem(BaseModel):
    feature_detected: str
    target_condition: str
    weight: float
    clinical_rationale: str
    guideline_citation: str


class NoiseItem(BaseModel):
    parameter: str
    value: str
    mechanism: str
    recommendation: str


class DecisionStep(BaseModel):
    step_number: int
    action: str
    condition_if_positive: str
    action_if_positive: str
    condition_if_negative: str
    action_if_negative: str
    guideline_basis: str


class PatientWarningFlags(BaseModel):
    red_flag_symptoms: List[str]
    immediate_patient_action: str
    emergency_contact: str


class CADDiagnosticReport(BaseModel):
    case_id: str
    patient_demographics: str
    primary_diagnosis: str
    icd10_code: str
    primary_rationale: List[str]
    differential_diagnoses: Dict[str, float]
    traceable_evidence: List[EvidenceItem]
    filtered_synthetic_noise: List[NoiseItem]
    next_steps_decision_tree: List[DecisionStep]
    patient_warning_instructions: PatientWarningFlags
    unnecessary_actions_avoided: List[str]
    guideline_references: List[str]
