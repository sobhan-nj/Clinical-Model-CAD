"""
Clinical World Model Protocols, Likelihood Ratios, Action Pool (Questions + Specific Exams/Tests),
EVSI Burden Costs, Penalty Gates, and Condition-Specific Decision Trees.
Grounded directly in CLINICAL_GUIDELINES_KB.md.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Literal
from cad_engine.models import DecisionBranch, SafetyNetInstructions


@dataclass(frozen=True)
class CasePreset:
    case_id: str
    title: str
    demographics: str
    chief_complaint_en: str
    chief_complaint_fa: str


CASE_PRESETS: Dict[str, CasePreset] = {
    "CASE_1": CasePreset(
        case_id="CASE_1",
        title="Case 1: 30yo Female — Nocturnal Awakenings, Tachypnea, Presyncope & Impending Doom",
        demographics="30-year-old female",
        chief_complaint_en=(
            "30-year-old female presenting with 3 nocturnal awakenings around 2-3 AM over the past week, "
            "marked tachypnea (rapid breathing), presyncope (near-fainting/dizziness without full syncope), "
            "and an intense sense of impending doom."
        ),
        chief_complaint_fa=(
            "خانم ۳۰ ساله که در هفته اخیر ۳ شب ساعت ۲ تا ۳ بامداد ناگهانی با نفس‌نفس زدن، "
            "سرگیجه و حالت نزدیک به افتادن (بدون از دست دادن کامل هوشیاری) و دلهره شدید از خواب بیدار شده است."
        ),
    ),
    "CASE_2_TEMPLATE": CasePreset(
        case_id="CASE_2",
        title="Case 2: 30yo Female — Paroxysmal Palpitations / Panic Mimic (Evaluator Case 2)",
        demographics="30-year-old female",
        chief_complaint_en=(
            "30-year-old female presenting with recurrent acute episodes of palpitations, dyspnea, and lightheadedness."
        ),
        chief_complaint_fa="خانم ۳۰ ساله با حملات راجعه تپش قلب، تنگی نفس و سبکی سر.",
    ),
    "CASE_3_TEMPLATE": CasePreset(
        case_id="CASE_3",
        title="Case 3: 30yo Female — Paroxysmal Autonomic Spell (Evaluator Case 3)",
        demographics="30-year-old female",
        chief_complaint_en=(
            "30-year-old female presenting with episodic autonomic surge, sweating, dizziness, and acute distress."
        ),
        chief_complaint_fa="خانم ۳۰ ساله با حملات ناگهانی افزایش ضربان، تعریق، سرگیجه و اضطراب حاد.",
    ),
}


@dataclass(frozen=True)
class ConditionMeta:
    key: str
    name: str
    icd10: str
    prior: float
    high_risk_tail_threshold: float
    citation: str


CONDITIONS: Dict[str, ConditionMeta] = {
    "PANIC_DISORDER": ConditionMeta(
        key="PANIC_DISORDER",
        name="Nocturnal Panic Attack (Panic Disorder)",
        icd10="F41.0 / DSM-5-TR 300.01",
        prior=0.35,
        high_risk_tail_threshold=1.0,
        citation="APA DSM-5-TR (2022) 300.01 (F41.0); NICE CG113",
    ),
    "PSVT": ConditionMeta(
        key="PSVT",
        name="Paroxysmal Supraventricular Tachycardia (PSVT / AVNRT / AVRT)",
        icd10="I47.1",
        prior=0.25,
        high_risk_tail_threshold=0.08,
        citation="2015 ACC/AHA/HRS Adult SVT Guideline (Circulation 2016;133:e506-e574)",
    ),
    "PHEOCHROMOCYTOMA": ConditionMeta(
        key="PHEOCHROMOCYTOMA",
        name="Pheochromocytoma / Paraganglioma",
        icd10="D35.00",
        prior=0.12,
        high_risk_tail_threshold=0.06,
        citation="2014 Endocrine Society Pheochromocytoma Guideline (JCEM 2014;99:1915-1942)",
    ),
    "HYPOGLYCEMIA": ConditionMeta(
        key="HYPOGLYCEMIA",
        name="Nocturnal Hypoglycemia / Insulinoma",
        icd10="E16.2",
        prior=0.08,
        high_risk_tail_threshold=0.06,
        citation="2009 Endocrine Society Adult Hypoglycemic Disorders Guideline (JCEM 2009;94:709-728)",
    ),
    "HYPERTHYROIDISM": ConditionMeta(
        key="HYPERTHYROIDISM",
        name="Hyperthyroidism / Thyrotoxicosis",
        icd10="E05.90",
        prior=0.08,
        high_risk_tail_threshold=0.08,
        citation="2016 ATA Guidelines for Hyperthyroidism (Thyroid 2016;26:1343-1421)",
    ),
    "PULMONARY_EMBOLISM": ConditionMeta(
        key="PULMONARY_EMBOLISM",
        name="Acute Pulmonary Embolism (PE)",
        icd10="I26.99",
        prior=0.06,
        high_risk_tail_threshold=0.05,
        citation="ESC Acute PE Guidelines + Wells Score & PERC Rule",
    ),
    "NOCTURNAL_ASTHMA": ConditionMeta(
        key="NOCTURNAL_ASTHMA",
        name="Nocturnal Asthma / Bronchospasm",
        icd10="J45.909",
        prior=0.06,
        high_risk_tail_threshold=0.08,
        citation="GINA Global Strategy for Asthma Management and Prevention (2023)",
    ),
}


@dataclass(frozen=True)
class ObservationSpec:
    feature_id: str
    label: str
    guideline_ref: str
    likelihood_ratios: Dict[str, tuple[float, float]]


OBSERVATION_SPECS: Dict[str, ObservationSpec] = {
    "perioral_digital_paresthesia": ObservationSpec(
        feature_id="perioral_digital_paresthesia",
        label="Perioral / acral paresthesias with hyperventilation peaking <10 min",
        guideline_ref="DSM-5-TR Panic Specifier + Hyperventilation Hypocapnia Physiology",
        likelihood_ratios={
            "PANIC_DISORDER": (4.5, 0.45),
            "PSVT": (0.6, 1.1),
            "PHEOCHROMOCYTOMA": (0.5, 1.1),
            "HYPOGLYCEMIA": (0.6, 1.05),
            "HYPERTHYROIDISM": (0.7, 1.05),
            "PULMONARY_EMBOLISM": (0.7, 1.05),
            "NOCTURNAL_ASTHMA": (0.6, 1.05),
        },
    ),
    "abrupt_switch_palpitations": ObservationSpec(
        feature_id="abrupt_switch_palpitations",
        label="Instantaneous 'light-switch' onset & termination of rapid palpitations",
        guideline_ref="2015 ACC/AHA/HRS Adult SVT Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.25, 1.4),
            "PSVT": (9.0, 0.18),
            "PHEOCHROMOCYTOMA": (0.8, 1.05),
            "HYPOGLYCEMIA": (0.4, 1.05),
            "HYPERTHYROIDISM": (0.7, 1.05),
            "PULMONARY_EMBOLISM": (0.5, 1.05),
            "NOCTURNAL_ASTHMA": (0.4, 1.05),
        },
    ),
    "classic_pheo_triad": ObservationSpec(
        feature_id="classic_pheo_triad",
        label="Severe episodic pounding headache + drenching sweats + BP spikes",
        guideline_ref="2014 Endocrine Society Pheochromocytoma Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.35, 1.15),
            "PSVT": (0.5, 1.05),
            "PHEOCHROMOCYTOMA": (10.0, 0.2),
            "HYPOGLYCEMIA": (1.2, 0.95),
            "HYPERTHYROIDISM": (1.3, 0.95),
            "PULMONARY_EMBOLISM": (0.4, 1.05),
            "NOCTURNAL_ASTHMA": (0.3, 1.05),
        },
    ),
    "anticipatory_anxiety": ObservationSpec(
        feature_id="anticipatory_anxiety",
        label="Persistent daytime worry / behavioral avoidance of future attacks (DSM-5 Criterion B)",
        guideline_ref="APA DSM-5-TR Panic Disorder Criterion B (300.01)",
        likelihood_ratios={
            "PANIC_DISORDER": (3.8, 0.3),
            "PSVT": (0.9, 1.05),
            "PHEOCHROMOCYTOMA": (0.7, 1.05),
            "HYPOGLYCEMIA": (0.6, 1.05),
            "HYPERTHYROIDISM": (1.1, 0.98),
            "PULMONARY_EMBOLISM": (0.5, 1.05),
            "NOCTURNAL_ASTHMA": (0.7, 1.05),
        },
    ),
    "whipple_sugar_relief": ObservationSpec(
        feature_id="whipple_sugar_relief",
        label="Prompt resolution with carbohydrate/sugar intake or documented low glucose",
        guideline_ref="2009 Endocrine Society Adult Hypoglycemia Guideline (Whipple's Triad)",
        likelihood_ratios={
            "PANIC_DISORDER": (0.2, 1.15),
            "PSVT": (0.2, 1.05),
            "PHEOCHROMOCYTOMA": (0.3, 1.05),
            "HYPOGLYCEMIA": (14.0, 0.15),
            "HYPERTHYROIDISM": (0.4, 1.05),
            "PULMONARY_EMBOLISM": (0.2, 1.05),
            "NOCTURNAL_ASTHMA": (0.2, 1.05),
        },
    ),
    "hyperthyroid_systemic": ObservationSpec(
        feature_id="hyperthyroid_systemic",
        label="Heat intolerance, unintentional weight loss, fine tremor, or menstrual/bowel change",
        guideline_ref="2016 ATA Hyperthyroidism Guidelines",
        likelihood_ratios={
            "PANIC_DISORDER": (0.5, 1.1),
            "PSVT": (0.7, 1.02),
            "PHEOCHROMOCYTOMA": (1.2, 0.95),
            "HYPOGLYCEMIA": (0.6, 1.02),
            "HYPERTHYROIDISM": (8.5, 0.25),
            "PULMONARY_EMBOLISM": (0.5, 1.02),
            "NOCTURNAL_ASTHMA": (0.5, 1.02),
        },
    ),
    "pe_pleuritic_risk": ObservationSpec(
        feature_id="pe_pleuritic_risk",
        label="Pleuritic chest pain, unilateral calf swelling, hemoptysis, or OCP/immobilization risk",
        guideline_ref="ESC PE Guidelines + Wells / PERC Rule",
        likelihood_ratios={
            "PANIC_DISORDER": (0.35, 1.12),
            "PSVT": (0.5, 1.05),
            "PHEOCHROMOCYTOMA": (0.4, 1.05),
            "HYPOGLYCEMIA": (0.3, 1.05),
            "HYPERTHYROIDISM": (0.4, 1.05),
            "PULMONARY_EMBOLISM": (11.0, 0.2),
            "NOCTURNAL_ASTHMA": (0.8, 1.0),
        },
    ),
    "wheezing_bronchospasm": ObservationSpec(
        feature_id="wheezing_bronchospasm",
        label="Audible expiratory wheezing, chronic cough, or SABA inhaler relief",
        guideline_ref="GINA 2023 Nocturnal Asthma Strategy",
        likelihood_ratios={
            "PANIC_DISORDER": (0.4, 1.1),
            "PSVT": (0.4, 1.05),
            "PHEOCHROMOCYTOMA": (0.4, 1.05),
            "HYPOGLYCEMIA": (0.4, 1.05),
            "HYPERTHYROIDISM": (0.5, 1.02),
            "PULMONARY_EMBOLISM": (0.9, 1.0),
            "NOCTURNAL_ASTHMA": (12.0, 0.2),
        },
    ),
    "ekg_svt_or_preexcitation": ObservationSpec(
        feature_id="ekg_svt_or_preexcitation",
        label="12-lead ECG / telemetry shows SVT, delta wave (WPW), or significant arrhythmia",
        guideline_ref="2015 ACC/AHA/HRS SVT + 2017 Syncope Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.05, 1.35),
            "PSVT": (18.0, 0.45),
            "PHEOCHROMOCYTOMA": (0.8, 1.0),
            "HYPOGLYCEMIA": (0.4, 1.0),
            "HYPERTHYROIDISM": (1.5, 0.95),
            "PULMONARY_EMBOLISM": (0.7, 1.0),
            "NOCTURNAL_ASTHMA": (0.4, 1.0),
        },
    ),
    "lab_tsh_suppressed": ObservationSpec(
        feature_id="lab_tsh_suppressed",
        label="Suppressed serum TSH (<0.1 mIU/L) / elevated Free T4",
        guideline_ref="2016 ATA Hyperthyroidism Guidelines",
        likelihood_ratios={
            "PANIC_DISORDER": (0.05, 1.15),
            "PSVT": (0.8, 1.0),
            "PHEOCHROMOCYTOMA": (0.5, 1.0),
            "HYPOGLYCEMIA": (0.4, 1.0),
            "HYPERTHYROIDISM": (25.0, 0.08),
            "PULMONARY_EMBOLISM": (0.4, 1.0),
            "NOCTURNAL_ASTHMA": (0.4, 1.0),
        },
    ),
    "lab_hypoglycemia_documented": ObservationSpec(
        feature_id="lab_hypoglycemia_documented",
        label="Documented plasma/fingerstick glucose <55 mg/dL during spell",
        guideline_ref="2009 Endocrine Society Adult Hypoglycemia Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.05, 1.12),
            "PSVT": (0.2, 1.0),
            "PHEOCHROMOCYTOMA": (0.2, 1.0),
            "HYPOGLYCEMIA": (25.0, 0.15),
            "HYPERTHYROIDISM": (0.3, 1.0),
            "PULMONARY_EMBOLISM": (0.2, 1.0),
            "NOCTURNAL_ASTHMA": (0.2, 1.0),
        },
    ),
    "lab_pe_ddimer_positive": ObservationSpec(
        feature_id="lab_pe_ddimer_positive",
        label="Elevated D-dimer (>=500 ng/mL) or hypoxemia (SpO2 <=94%)",
        guideline_ref="ESC PE Guidelines",
        likelihood_ratios={
            "PANIC_DISORDER": (0.2, 1.1),
            "PSVT": (0.4, 1.0),
            "PHEOCHROMOCYTOMA": (0.4, 1.0),
            "HYPOGLYCEMIA": (0.3, 1.0),
            "HYPERTHYROIDISM": (0.4, 1.0),
            "PULMONARY_EMBOLISM": (9.0, 0.1),
            "NOCTURNAL_ASTHMA": (0.8, 1.0),
        },
    ),
    "lab_hypertension_crisis_or_metanephrines": ObservationSpec(
        feature_id="lab_hypertension_crisis_or_metanephrines",
        label="Severe paroxysmal hypertension (>=180/110) or elevated metanephrines",
        guideline_ref="2014 Endocrine Society Pheochromocytoma Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.1, 1.18),
            "PSVT": (0.4, 1.0),
            "PHEOCHROMOCYTOMA": (24.0, 0.12),
            "HYPOGLYCEMIA": (0.4, 1.0),
            "HYPERTHYROIDISM": (0.8, 1.0),
            "PULMONARY_EMBOLISM": (0.4, 1.0),
            "NOCTURNAL_ASTHMA": (0.3, 1.0),
        },
    ),
    "lab_spirometry_reversible": ObservationSpec(
        feature_id="lab_spirometry_reversible",
        label="Spirometry bronchodilator reversibility (>=12% & >=200 mL FEV1) or low PEF",
        guideline_ref="GINA 2023 Asthma Guideline",
        likelihood_ratios={
            "PANIC_DISORDER": (0.1, 1.12),
            "PSVT": (0.3, 1.0),
            "PHEOCHROMOCYTOMA": (0.3, 1.0),
            "HYPOGLYCEMIA": (0.3, 1.0),
            "HYPERTHYROIDISM": (0.4, 1.0),
            "PULMONARY_EMBOLISM": (0.5, 1.0),
            "NOCTURNAL_ASTHMA": (22.0, 0.15),
        },
    ),
    "lab_basic_panel_organic_abnormality": ObservationSpec(
        feature_id="lab_basic_panel_organic_abnormality",
        label="Clinically significant non-noise abnormality on CBC/Iron/LFT/RFT (e.g. Hb <10, Cr >1.5)",
        guideline_ref="Standard Internal Medicine Evaluation (Signal vs Synthetic Noise)",
        likelihood_ratios={
            "PANIC_DISORDER": (0.35, 1.15),
            "PSVT": (1.1, 1.0),
            "PHEOCHROMOCYTOMA": (1.1, 1.0),
            "HYPOGLYCEMIA": (1.2, 1.0),
            "HYPERTHYROIDISM": (1.1, 1.0),
            "PULMONARY_EMBOLISM": (1.1, 1.0),
            "NOCTURNAL_ASTHMA": (1.0, 1.0),
        },
    ),
}


@dataclass(frozen=True)
class ProtocolAction:
    action_id: str
    action_kind: Literal["QUESTION", "EXAM_OR_LAB"]
    target_features: List[str]
    clinical_objective: str
    guideline_refs: List[str]
    question_en: str
    question_fa: str
    # EVSI parameters (adopted from POMDP/MediQ/BAMD):
    # - burden_cost: diagnostic/resource penalty so zero-burden history questions precede tests naturally
    # - gated_condition / min_condition_prob: prevents ordering specialized tests unless clinically justified (avoids negative penalty!)
    burden_cost: float = 0.02
    gated_condition: str = ""
    min_condition_prob: float = 0.0


PROTOCOL_ACTIONS: List[ProtocolAction] = [
    # --- 5 HIGH-YIELD DISCRIMINATING QUESTIONS (Zero Resource Burden) ---
    ProtocolAction(
        action_id="Q_SOMATIC_PARESTHESIA_CURVE",
        action_kind="QUESTION",
        target_features=["perioral_digital_paresthesia"],
        clinical_objective="Assess DSM-5-TR panic somatic cluster (hyperventilation paresthesias) and peak <10 min curve.",
        guideline_refs=["APA DSM-5-TR (2022) Panic Disorder 300.01"],
        question_en=(
            "During these 2-3 AM awakenings, do you notice tingling or numbness around your lips or fingertips, "
            "and how many minutes does it take for the symptoms to peak and then subside?"
        ),
        question_fa=(
            "وقتی ساعت ۲ تا ۳ شب از خواب می‌پرید، آیا گزگز یا بی‌حسی دور لب‌ها و نوک انگشتان هم دارید؟ "
            "و چند دقیقه طول می‌کشه تا علائم به اوج برسه و چطور فروکش می‌کنه؟"
        ),
        burden_cost=0.02,
    ),
    ProtocolAction(
        action_id="Q_CARDIAC_SWITCH_AND_HEADACHE",
        action_kind="QUESTION",
        target_features=["abrupt_switch_palpitations", "classic_pheo_triad"],
        clinical_objective="Differentiate instantaneous 'light-switch' PSVT (2015 ACC/AHA SVT) and Pheochromocytoma triad (2014 Endocrine Society).",
        guideline_refs=[
            "2015 ACC/AHA/HRS SVT Guideline",
            "2014 Endocrine Society Pheochromocytoma Guideline",
        ],
        question_en=(
            "When your heart races, does it start and stop instantaneously like flipping a light switch, or build up gradually? "
            "Also, do you get a severe pounding headache or drenching sweats during the spell?"
        ),
        question_fa=(
            "تپش قلب شما چطور شروع و تمام میشه؟ آیا ناگهانی مثل کلید برق در یک ثانیه شروع و قطع میشه یا کم‌کم بالا میره؟ "
            "همچنین آیا همزمان سردرد شدید کوبنده یا تعریق شدید (خیس عرق شدن) دارید؟"
        ),
        burden_cost=0.02,
    ),
    ProtocolAction(
        action_id="Q_ANTICIPATORY_ANXIETY",
        action_kind="QUESTION",
        target_features=["anticipatory_anxiety"],
        clinical_objective="Evaluate DSM-5-TR Criterion B (persistent daytime worry/avoidance between attacks).",
        guideline_refs=["APA DSM-5-TR Panic Disorder Criterion B"],
        question_en=(
            "Between these episodes during the daytime, do you persistently worry about having another attack "
            "or avoid certain activities/places because of that fear?"
        ),
        question_fa=(
            "آیا بین این حملات در طول روز هم دائماً نگران تکرار شدن حمله هستید یا به خاطر این ترس از برخی کارها یا مکان‌ها دوری می‌کنید؟"
        ),
        burden_cost=0.02,
    ),
    ProtocolAction(
        action_id="Q_METABOLIC_THYROID_SUGAR",
        action_kind="QUESTION",
        target_features=["whipple_sugar_relief", "hyperthyroid_systemic"],
        clinical_objective="Screen for Whipple's triad hypoglycemia (2009 Endocrine Society) and thyrotoxicosis (2016 ATA).",
        guideline_refs=[
            "2009 Endocrine Society Adult Hypoglycemia Guideline",
            "2016 ATA Hyperthyroidism Guidelines",
        ],
        question_en=(
            "Do the spells stop quickly if you eat sugar or drink sweet fluids? "
            "Have you also noticed persistent heat intolerance, hand tremors, or unintentional weight loss recently?"
        ),
        question_fa=(
            "آیا با خوردن خوراکی شیرین یا آب‌قند علائم سریع برطرف میشه؟ "
            "و آیا اخیراً عدم تحمل گرما، لرزش ظریف دست یا کاهش وزن ناخواسته هم داشته‌اید؟"
        ),
        burden_cost=0.02,
    ),
    ProtocolAction(
        action_id="Q_CARDIOPULM_PE_ASTHMA",
        action_kind="QUESTION",
        target_features=["pe_pleuritic_risk", "wheezing_bronchospasm"],
        clinical_objective="Rule out Pulmonary Embolism (Wells/PERC: pleuritic pain, OCPs, leg swelling) and Nocturnal Asthma (GINA 2023).",
        guideline_refs=[
            "ESC Acute PE Guidelines + Wells/PERC",
            "GINA 2023 Nocturnal Asthma",
        ],
        question_en=(
            "Do you have sharp chest pain worse on deep breath, audible wheezing, one-sided leg swelling, "
            "or take oral contraceptives / diet pills / excessive caffeine?"
        ),
        question_fa=(
            "آیا درد قفسه سینه دارید که با نفس عمیق بدتر بشه، صدای خس‌خس سینه، یا تورم یک‌طرفه پا؟ "
            "و آیا قرص ضدبارداری، قرص لاغری یا کافئین زیاد مصرف می‌کنید؟"
        ),
        burden_cost=0.02,
    ),
    # --- SPECIFIC TARGETED EXAM / TEST ACTIONS (EVSI + Penalty-Gated) ---
    ProtocolAction(
        action_id="TEST_VITALS_ORTHO_ECG",
        action_kind="EXAM_OR_LAB",
        target_features=["ekg_svt_or_preexcitation"],
        clinical_objective="2017 ACC/AHA Syncope mandatory bedside exam: orthostatic BP/HR, SpO2, and resting 12-lead ECG (check PSVT/WPW/QTc).",
        guideline_refs=[
            "2017 ACC/AHA/HRS Syncope Guideline (Class I)",
            "2015 ACC/AHA/HRS SVT Guideline",
        ],
        question_en=(
            "[TEST REQUEST 1: Vitals + 12-Lead ECG] Please provide resting & orthostatic vital signs (BP, HR, SpO2) "
            "and a resting 12-lead ECG."
        ),
        question_fa=(
            "[درخواست معاینه/تست: علائم حیاتی + نوار قلب] لطفاً فشار خون خوابیده و ایستاده، ضربان قلب، اکسیژن و نتیجه نوار قلب ۱۲ لید را ارسال کنید."
        ),
        burden_cost=0.12,
        gated_condition="PSVT",
        min_condition_prob=0.14,
    ),
    ProtocolAction(
        action_id="TEST_BLOOD_PANEL_BASIC",
        action_kind="EXAM_OR_LAB",
        target_features=["lab_basic_panel_organic_abnormality"],
        clinical_objective="Core Blood Panel (CBC diff, Iron profile / Ferritin, LFT, Renal function) with synthetic lab noise filtering.",
        guideline_refs=[
            "Competition Blood Panel Protocol + Catecholamine Noise Filter",
        ],
        question_en=(
            "[TEST REQUEST: Core Blood Panel] Please provide the blood panel results "
            "(CBC diff, Iron profile / Ferritin, LFT, Renal function)."
        ),
        question_fa=(
            "[درخواست آزمایش خون پایه] لطفاً نتایج آزمایش CBC diff، پروفایل آهن/فریتین، آزمایش کبدی (LFT) و کلیوی (RFT) را ارسال کنید."
        ),
        burden_cost=0.14,
    ),
    ProtocolAction(
        action_id="TEST_TSH_METABOLIC",
        action_kind="EXAM_OR_LAB",
        target_features=["lab_tsh_suppressed", "lab_hypoglycemia_documented"],
        clinical_objective="Targeted Endocrine/Metabolic Test: Serum TSH / Free T4 and Plasma/Fingerstick Glucose during or near spell.",
        guideline_refs=[
            "2016 ATA Hyperthyroidism Guidelines",
            "2009 Endocrine Society Adult Hypoglycemia Guideline",
        ],
        question_en=(
            "[TEST REQUEST: TSH & Glucose] Please provide Serum TSH (with Free T4 if available) and blood/fingerstick Glucose."
        ),
        question_fa=(
            "[درخواست آزمایش: تیروئید و قند خون] لطفاً نتیجه آزمایش TSH (و در صورت وجود Free T4) و قند خون را ارسال کنید."
        ),
        burden_cost=0.15,
    ),
    ProtocolAction(
        action_id="TEST_METANEPHRINES",
        action_kind="EXAM_OR_LAB",
        target_features=["lab_hypertension_crisis_or_metanephrines"],
        clinical_objective="2014 Endocrine Society Class I test for suspected Pheochromocytoma: supine plasma free metanephrines or 24h urine metanephrines.",
        guideline_refs=[
            "2014 Endocrine Society Pheochromocytoma Guideline (Class I)",
        ],
        question_en=(
            "[TEST REQUEST: Plasma/Urine Metanephrines] Please provide supine plasma free metanephrines (or 24-hour urine fractionated metanephrines) and spell BP."
        ),
        question_fa=(
            "[درخواست آزمایش تخصصی: متانفرین‌ها] لطفاً نتیجه آزمایش متانفرین‌های آزاد پلاسما (یا ادرار ۲۴ ساعته) و فشار خون حین حمله را ارسال کنید."
        ),
        burden_cost=0.16,
        gated_condition="PHEOCHROMOCYTOMA",
        min_condition_prob=0.14,
    ),
    ProtocolAction(
        action_id="TEST_DDIMER_PE",
        action_kind="EXAM_OR_LAB",
        target_features=["lab_pe_ddimer_positive"],
        clinical_objective="ESC Acute PE Rule-Out: High-sensitivity D-dimer (with SpO2 / Wells-PERC status).",
        guideline_refs=[
            "ESC Acute PE Guidelines + Wells/PERC",
        ],
        question_en=(
            "[TEST REQUEST: D-dimer & SpO2] Please provide a high-sensitivity D-dimer result and resting oxygen saturation (SpO2)."
        ),
        question_fa=(
            "[درخواست آزمایش: D-dimer و اکسیژن] لطفاً نتیجه آزمایش D-dimer و میزان اشباع اکسیژن خون (SpO2) را ارسال کنید."
        ),
        burden_cost=0.16,
        gated_condition="PULMONARY_EMBOLISM",
        min_condition_prob=0.14,
    ),
    ProtocolAction(
        action_id="TEST_SPIROMETRY_PEF",
        action_kind="EXAM_OR_LAB",
        target_features=["lab_spirometry_reversible"],
        clinical_objective="GINA 2023 Asthma confirmation: Spirometry with post-bronchodilator reversibility or peak expiratory flow.",
        guideline_refs=[
            "GINA Global Strategy (2023)",
        ],
        question_en=(
            "[TEST REQUEST: Spirometry / Peak Flow] Please provide spirometry (FEV1/FVC and bronchodilator response) or peak flow results."
        ),
        question_fa=(
            "[درخواست تست تنفس: اسپیرومتری] لطفاً نتیجه تست تنفسی اسپیرومتری (پاسخ به برونکودیلاتور) یا پیک‌فلو را ارسال کنید."
        ),
        burden_cost=0.16,
        gated_condition="NOCTURNAL_ASTHMA",
        min_condition_prob=0.14,
    ),
]


def get_decision_tree_for_condition(cond_key: str) -> List[DecisionBranch]:
    """Returns condition-specific conditional branching tree anchored to clinical guidelines."""
    if cond_key == "PSVT":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Confirm Rhythm & Pre-Excitation Substrate",
                action="Obtain immediate 12-lead ECG (during episode if possible) and 24-48h Holter / event monitor.",
                condition_if_positive="If regular narrow-complex SVT or baseline WPW delta wave is captured",
                action_if_positive="Establish SVT/AVNRT/AVRT diagnosis; urgent Cardiology/EP referral for catheter ablation consideration [2015 ACC/AHA/HRS SVT, Class I].",
                condition_if_negative="If ambulatory telemetry during symptomatic spells shows only sinus tachycardia",
                action_if_negative="Rules out re-entrant SVT; pivot evaluation to panic disorder, hyperthyroidism, or POTS.",
                guideline_basis="2015 ACC/AHA/HRS Adult SVT Guideline (Class I, Level B-R)",
            ),
            DecisionBranch(
                step_number=2,
                step_title="Acute Episode Termination Protocol",
                action="Assess hemodynamic stability during tachycardia and apply stepwise acute conversion.",
                condition_if_positive="If hemodynamically stable regular narrow-QRS SVT",
                action_if_positive="Perform Modified Valsalva maneuver first; if refractory, administer IV Adenosine 6 mg rapid push (+12 mg if needed) [Class I].",
                condition_if_negative="If hemodynamically unstable (hypotension, altered mental status, ischemic chest pain)",
                action_if_negative="Perform immediate synchronized electrical cardioversion [Class I].",
                guideline_basis="2015 ACC/AHA/HRS Adult SVT Guideline (Class I)",
            ),
            DecisionBranch(
                step_number=3,
                step_title="Exclude Structural & Metabolic Triggers",
                action="Order serum TSH, electrolytes (K, Mg), and transthoracic echocardiogram.",
                condition_if_positive="If TSH suppressed or structural abnormality detected",
                action_if_positive="Treat underlying thyrotoxicosis or structural heart disease concurrently.",
                condition_if_negative="If TSH, electrolytes, and echocardiogram are normal",
                action_if_negative="Proceed with elective EP ablation or AV nodal blocker maintenance (diltiazem/metoprolol, avoiding AV blockers in pre-excited AF).",
                guideline_basis="2015 ACC/AHA/HRS SVT + 2017 ACC/AHA Syncope Guideline",
            ),
        ]

    if cond_key == "PHEOCHROMOCYTOMA":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Confirmatory Biochemical Screening",
                action="Measure plasma free metanephrines (drawn supine after rest) or 24-hour urine fractionated metanephrines.",
                condition_if_positive="If metanephrines are >=3-4x upper limit of normal",
                action_if_positive="Proceed to abdominal/adrenal thin-slice CT or MRI to localize tumor; urgent Endocrinology & Endocrine Surgery referral.",
                condition_if_negative="If supine plasma free metanephrines are completely normal",
                action_if_negative="Effectively rules out pheochromocytoma (>97% sensitivity); evaluate for panic disorder or hyperthyroidism.",
                guideline_basis="2014 Endocrine Society Pheochromocytoma Guideline (Class I)",
            ),
            DecisionBranch(
                step_number=2,
                step_title="Mandatory Alpha-First Hemodynamic Blockade",
                action="Control paroxysmal hypertension and tachycardia safely prior to any intervention.",
                condition_if_positive="If biochemical testing confirms or strongly suspects pheochromocytoma",
                action_if_positive="Initiate alpha-adrenergic blockade FIRST (phenoxybenzamine or doxazosin + high-Na/fluid intake) for 7-14 days; ONLY add beta-blocker 2-3 days AFTER adequate alpha-blockade.",
                condition_if_negative="If pheochromocytoma is excluded biochemically",
                action_if_negative="Safe to use standard beta-blockers or psychiatric/cardiac therapies as indicated.",
                guideline_basis="2014 Endocrine Society Guideline — CRITICAL: Beta-blocker before alpha-blockade is contraindicated (fatal hypertensive crisis risk).",
            ),
            DecisionBranch(
                step_number=3,
                step_title="Genetic & Baseline Cardiac Check",
                action="Obtain 12-lead ECG and refer for genetic counseling (SDHx/RET/VHL) if confirmed.",
                condition_if_positive="If mass localized and patient stabilized on alpha+beta blockade",
                action_if_positive="Schedule laparoscopic adrenalectomy with dedicated anesthesia monitoring.",
                condition_if_negative="If imaging negative despite positive metanephrines",
                action_if_negative="Evaluate for extra-adrenal paraganglioma with functional imaging (68Ga-DOTATATE PET or MIBG).",
                guideline_basis="2014 Endocrine Society Pheochromocytoma Guideline",
            ),
        ]

    if cond_key == "HYPOGLYCEMIA":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Document Whipple's Triad",
                action="Verify plasma glucose <55 mg/dL during symptoms and symptom resolution after carbohydrate intake.",
                condition_if_positive="If Whipple's triad is confirmed",
                action_if_positive="Perform supervised 72-hour fast (or draw during spontaneous spell): glucose, insulin, C-peptide, proinsulin, beta-hydroxybutyrate, sulfonylurea screen.",
                condition_if_negative="If glucose during typical nocturnal spells is >=70 mg/dL",
                action_if_negative="Hypoglycemia is excluded; shift workup to Nocturnal Panic Disorder or PSVT.",
                guideline_basis="2009 Endocrine Society Adult Hypoglycemic Disorders Guideline",
            ),
            DecisionBranch(
                step_number=2,
                step_title="Distinguish Endogenous Insulinoma vs Exogenous Cause",
                action="Interpret fasting termination labs prior to glucose rescue.",
                condition_if_positive="If insulin >=3 mIU/L, C-peptide >=0.2 nmol/L, low beta-hydroxybutyrate, negative sulfonylurea screen",
                action_if_positive="Diagnose endogenous hyperinsulinism (insulinoma); obtain multiphase pancreatic CT/MRI or EUS for localization.",
                condition_if_negative="If insulin high but C-peptide suppressed",
                action_if_negative="Evaluate for exogenous insulin exposure; review medications.",
                guideline_basis="2009 Endocrine Society Hypoglycemia Guideline",
            ),
        ]

    if cond_key == "HYPERTHYROIDISM":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Confirm Thyrotoxicosis & Control Adrenergic Symptoms",
                action="Verify serum TSH, Free T4, Total/Free T3, and resting 12-lead ECG.",
                condition_if_positive="If TSH suppressed (<0.01 mIU/L) with elevated Free T4/T3",
                action_if_positive="Initiate Propranolol (10-40 mg TID/QID) for rapid symptom relief (after excluding pheochromocytoma) + check TRAb/TSI or thyroid uptake scan.",
                condition_if_negative="If TSH and Free T4 are normal",
                action_if_negative="Thyrotoxicosis excluded; proceed with Panic Disorder / arrhythmia workup.",
                guideline_basis="2016 ATA Hyperthyroidism Guidelines",
            ),
            DecisionBranch(
                step_number=2,
                step_title="Definitive Antithyroid Therapy",
                action="Review etiology (Graves disease vs toxic nodule vs thyroiditis) and pregnancy plans.",
                condition_if_positive="If Graves disease confirmed",
                action_if_positive="Refer to Endocrinology for Methimazole (avoiding PTU unless 1st trimester pregnancy/storm) vs RAI or surgery.",
                condition_if_negative="If subacute/painless thyroiditis",
                action_if_negative="Supportive beta-blocker therapy and serial TSH monitoring without antithyroid drugs.",
                guideline_basis="2016 ATA Hyperthyroidism Guidelines",
            ),
        ]

    if cond_key == "PULMONARY_EMBOLISM":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Pre-Test Probability & Diagnostic Imaging",
                action="Calculate Wells' Score and PERC rule; obtain D-dimer or CT Pulmonary Angiography (CTPA).",
                condition_if_positive="If Wells >4 ('PE likely') OR (Wells <=4 with PERC+ and elevated D-dimer)",
                action_if_positive="Perform immediate CTPA; if positive for PE, risk-stratify RV strain (troponin, BNP, echo) and initiate anticoagulation (LMWH/DOAC).",
                condition_if_negative="If PERC negative (all 8 criteria) OR low Wells with negative high-sensitivity D-dimer",
                action_if_negative="PE safely ruled out; withhold anticoagulation and radiation, evaluate Panic / Asthma.",
                guideline_basis="ESC Acute PE Guidelines + Wells & PERC Criteria",
            ),
        ]

    if cond_key == "NOCTURNAL_ASTHMA":
        return [
            DecisionBranch(
                step_number=1,
                step_title="Confirm Reversible Airflow Obstruction",
                action="Perform spirometry with post-bronchodilator reversibility testing (and home peak-flow diary).",
                condition_if_positive="If FEV1 increases >=12% and >=200 mL post-bronchodilator",
                action_if_positive="Diagnose Asthma; initiate low-dose ICS-formoterol (GINA Track 1) and review nocturnal environmental/GERD triggers.",
                condition_if_negative="If spirometry and methacholine challenge are normal",
                action_if_negative="Rules out asthma; evaluate Panic Disorder or OSA.",
                guideline_basis="GINA Global Strategy (2023)",
            ),
        ]

    return [
        DecisionBranch(
            step_number=1,
            step_title="Exclude Paroxysmal Electrical Arrhythmia (Mandatory Syncope/Presyncope Pillar)",
            action="Obtain baseline 12-lead ECG + orthostatic vital signs, and 24-48h ambulatory Holter/patch monitor.",
            condition_if_positive="If ECG/Holter reveals PSVT, WPW delta wave, prolonged QTc, or significant arrhythmia",
            action_if_positive="Urgent Cardiology referral; teach modified Valsalva; initiate AV nodal blocker or EP ablation [2015 ACC/AHA SVT, Class I].",
            condition_if_negative="If ECG and telemetry during episodes show only sinus rhythm / sinus tachycardia",
            action_if_negative="Primary electrical cardiac etiology excluded; proceed to targeted endocrine check and panic management.",
            guideline_basis="2017 ACC/AHA/HRS Syncope Guideline + 2015 ACC/AHA/HRS SVT Guideline",
        ),
        DecisionBranch(
            step_number=2,
            step_title="Targeted Endocrine & Metabolic Exclusion",
            action="Check Serum TSH (with reflex Free T4), Electrolytes, and fingerstick/fasting glucose (if not already done).",
            condition_if_positive="If TSH suppressed (<0.1 mIU/L) or glucose <55 mg/dL during spell",
            action_if_positive="Treat thyrotoxicosis (Propranolol + Endocrinology) or evaluate Whipple's triad hypoglycemia.",
            condition_if_negative="If TSH, glucose, and basic electrolytes are normal (and stress WBC/borderline ferritin recognized as noise)",
            action_if_negative="Organic endocrine mimics excluded; confirms Nocturnal Panic Disorder (DSM-5-TR 300.01).",
            guideline_basis="DSM-5-TR Exclusion Criterion C + 2016 ATA Guidelines",
        ),
        DecisionBranch(
            step_number=3,
            step_title="First-Line Evidence-Based Panic Disorder Therapy",
            action="Offer shared decision-making between CBT and SSRI pharmacotherapy.",
            condition_if_positive="If patient accepts combined or pharmacological therapy",
            action_if_positive="Start SSRI low-and-slow (e.g., Sertraline 25 mg daily x1-2 weeks, titrate to 50-100 mg/day) + manualized CBT with interoceptive exposure [APA / NICE CG113].",
            condition_if_negative="If patient prefers non-pharmacological management",
            action_if_negative="Refer for structured CBT (cognitive restructuring + diaphragmatic breathing retraining to counter hypocapnia).",
            guideline_basis="NICE CG113 & APA Practice Guideline for Panic Disorder (Level A)",
        ),
        DecisionBranch(
            step_number=4,
            step_title="Acute Rescue & Benzodiazepine Stewardship",
            action="Provide non-habit-forming coping plan while SSRI/CBT takes effect (2-4 weeks).",
            condition_if_positive="If severe disabling nocturnal attacks impair safety/sleep during SSRI onset",
            action_if_positive="Use breathing retraining + optional short-term PRN Hydroxyzine 25 mg; strictly avoid routine/long-term benzodiazepines per NICE CG113.",
            condition_if_negative="If attacks are mild/improving with psychoeducation",
            action_if_negative="Continue CBT + sleep hygiene without rescue sedatives.",
            guideline_basis="NICE Clinical Guideline CG113",
        ),
    ]


def get_safety_net(cond_key: str) -> SafetyNetInstructions:
    base_flags = [
        "True syncope (complete loss of consciousness, falling, or head trauma).",
        "Crushing, substernal chest pressure radiating to left arm, jaw, or back.",
        "Sudden dyspnea with hemoptysis or unilateral painful calf swelling.",
        "Focal neurological deficits (facial droop, arm weakness, slurred speech) or persistent severe confusion.",
    ]
    if cond_key == "PSVT":
        base_flags.insert(0, "Sustained rapid palpitations >15-20 min accompanied by dizziness, chest pain, or fainting.")
    elif cond_key == "PHEOCHROMOCYTOMA":
        base_flags.insert(0, "Severe systolic blood pressure spike (>=180/120 mmHg) with pounding headache or visual changes.")
    return SafetyNetInstructions(
        red_flag_symptoms=base_flags,
        immediate_patient_action=(
            "Immediately call Emergency Medical Services (115) or go to the nearest Emergency Department. "
            "Do NOT drive yourself during an acute presyncopal or tachycardic episode."
        ),
        emergency_contact="EMS 115 / Nearest Emergency Department",
    )


def get_avoided_actions(cond_key: str, filtered_noise_params: List[str]) -> List[str]:
    avoided = [
        "AVOIDED: Routine Brain MRI / Head CT — Unindicated in absence of focal neurological deficits, trauma, or seizure semiology.",
        "AVOIDED: Emergent Coronary Angiography / Catheterization — Contraindicated in a low-risk 30yo female without ischemic ECG changes or troponin elevation.",
    ]
    if any("WBC" in p for p in filtered_noise_params) or cond_key == "PANIC_DISORDER":
        avoided.append(
            "AVOIDED: Empiric broad-spectrum antibiotics or sepsis lumbar puncture for mild afebrile leukocytosis (stress catecholamine demargination)."
        )
    if any("ALT" in p for p in filtered_noise_params):
        avoided.append("AVOIDED: Abdominal CT/ultrasound or hepatology biopsy for isolated borderline ALT (~40 U/L).")
    if cond_key == "PANIC_DISORDER":
        avoided.append("AVOIDED: Routine long-term benzodiazepine monotherapy (contraindicated by NICE CG113 due to dependence and worse outcomes).")
    if cond_key == "PHEOCHROMOCYTOMA":
        avoided.append("AVOIDED: Starting unopposed beta-blockers (e.g., propranolol/labetalol) prior to adequate alpha-adrenergic blockade (risk of fatal hypertensive crisis).")
    return avoided
