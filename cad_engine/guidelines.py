"""
Guideline Knowledge Base & Evidence Traceability Registry
Every diagnostic recommendation, rule-out criterion, and treatment decision
is mapped directly to internationally recognized clinical practice guidelines.
"""

from typing import Dict, List
from pydantic import BaseModel


class ClinicalCitation(BaseModel):
    condition: str
    guideline_name: str
    issuing_body: str
    year: int
    recommendation_summary: str
    evidence_level: str
    source_reference: str


GUIDELINE_REGISTRY: Dict[str, ClinicalCitation] = {
    "PANIC_DISORDER": ClinicalCitation(
        condition="Panic Disorder & Nocturnal Panic Attacks",
        guideline_name="Diagnostic and Statistical Manual of Mental Disorders, Fifth Edition, Text Revision (DSM-5-TR)",
        issuing_body="American Psychiatric Association (APA)",
        year=2022,
        recommendation_summary=(
            "Nocturnal panic attacks occur during non-REM sleep (stages 2-3) without nightmares. "
            "Diagnosis requires recurrent unexpected panic attacks with >=4 somatic/cognitive symptoms peaking within 10 minutes, "
            "followed by >=1 month of persistent worry about additional attacks or maladaptive behavior. "
            "Must strictly exclude physiological effects of a substance or another medical condition."
        ),
        evidence_level="Class I / Standard Diagnostic Criteria",
        source_reference="APA DSM-5-TR, Panic Disorder Diagnostic Criteria 300.01 (F41.0); APA Practice Guideline for the Treatment of Patients with Panic Disorder (2009/2010 update)",
    ),
    "SVT_ARRHYTHMIA": ClinicalCitation(
        condition="Paroxysmal Supraventricular Tachycardia (PSVT / AVNRT / AVRT)",
        guideline_name="2015 ACC/AHA/HRS Guideline for the Management of Adult Patients With Supraventricular Tachycardia",
        issuing_body="American College of Cardiology / American Heart Association / Heart Rhythm Society",
        year=2015,
        recommendation_summary=(
            "Patients with sudden-onset paroxysmal palpitations and presyncope should undergo 12-lead EKG. "
            "First-line acute therapy for stable regular narrow-QRS SVT: Vagal maneuvers (modified Valsalva), "
            "followed by rapid IV Adenosine (6 mg, followed by 12 mg if needed). "
            "Diagnostic confirmation via ambulatory telemetry/Holter when attacks are episodic."
        ),
        evidence_level="Class I, Level of Evidence B-R",
        source_reference="Circulation. 2016;133:e506-e574. DOI: 10.1161/CIR.0000000000000311",
    ),
    "PHEOCHROMOCYTOMA": ClinicalCitation(
        condition="Pheochromocytoma and Paraganglioma",
        guideline_name="Pheochromocytoma and Paraganglioma: An Endocrine Society Clinical Practice Guideline",
        issuing_body="The Endocrine Society",
        year=2014,
        recommendation_summary=(
            "Initial biochemical testing must include measurement of plasma free metanephrines or 24-hour urine fractionated metanephrines. "
            "Classic triad: episodic headache, diaphoresis, and tachycardia, often accompanied by episodic hypertension. "
            "CRITICAL: Non-selective beta-blockers must NEVER be started without prior alpha-adrenergic blockade (e.g., phenoxybenzamine) "
            "due to the risk of unopposed alpha-receptor stimulation and fatal hypertensive crisis."
        ),
        evidence_level="Class I, Strong Recommendation, Moderate Quality Evidence",
        source_reference="J Clin Endocrinol Metab. 2014;99(6):1915-1942. DOI: 10.1210/jc.2014-1498",
    ),
    "HYPOGLYCEMIA": ClinicalCitation(
        condition="Hypoglycemia in Non-Diabetic Adults",
        guideline_name="Evaluation and Management of Adult Hypoglycemic Disorders: An Endocrine Society Clinical Practice Guideline",
        issuing_body="The Endocrine Society",
        year=2009,
        recommendation_summary=(
            "Confirmation requires Whipple's Triad: (1) symptoms consistent with hypoglycemia, "
            "(2) documented low plasma glucose (<55 mg/dL [3.0 mmol/L]), and (3) relief of symptoms promptly after glucose administration. "
            "If insulinoma suspected: 72-hour supervised fasting test."
        ),
        evidence_level="Class I, Level of Evidence B",
        source_reference="J Clin Endocrinol Metab. 2009;94(3):709-728. DOI: 10.1210/jc.2008-1410",
    ),
    "SYNCOPE_PRESYNCOPE": ClinicalCitation(
        condition="Evaluation of Presyncope and Lightheadedness",
        guideline_name="2017 ACC/AHA/HRS Guideline for the Evaluation and Management of Patients With Syncope",
        issuing_body="ACC / AHA / HRS",
        year=2017,
        recommendation_summary=(
            "Detailed clinical history is the primary diagnostic tool. Distinguish cardiac cause (abrupt onset, presyncope without prodrome, palpitations) "
            "from vasovagal or hyperventilation-mediated presyncope (gradual prodrome, diaphoresis, circumoral paresthesias, situational trigger)."
        ),
        evidence_level="Class I, Level of Evidence B-NR",
        source_reference="Circulation. 2017;136:e60-e122. DOI: 10.1161/CIR.0000000000000499",
    ),
    "ASTHMA_NOCTURNAL": ClinicalCitation(
        condition="Nocturnal Asthma and Bronchospasm",
        guideline_name="Global Strategy for Asthma Management and Prevention",
        issuing_body="Global Initiative for Asthma (GINA)",
        year=2023,
        recommendation_summary=(
            "Nocturnal awakenings with cough, wheezing, or air hunger reflect circadian increase in airway inflammation and vagal tone. "
            "Diagnosis confirmed via spirometry with post-bronchodilator reversibility test."
        ),
        evidence_level="Evidence Level A",
        source_reference="GINA 2023 Executive Summary; Available from ginasthma.org",
    ),
}
