# RACE KNOWLEDGE BASE & COMPETITION GROUND TRUTH

**Challenge**: Clinical CAD System for Approach to Panic Attack  
**Host & Mock Patient Evaluator**: Amir Safavi  
**Evaluation Target**: 3 Real-World Inspired Patient Cases  

---

## 1. OFFICIAL COMPETITION MESSAGES & RULES LOG

| Timestamp | Source | Raw Transcript / Message | Operational Rule Extracted |
| :--- | :--- | :--- | :--- |
| **8:17 AM** | Amir Safavi | *«mikhaim ye bimari ro tashkhis bedim ba ye seri rule... tahesh 3 ta case hast ke bayad systemeton javab bedee...»* | Exactly **3 cases** will be evaluated at the end. |
| **8:17 AM** | Amir Safavi | *«کیسمون از یک کیس واقعی الهام گرفته شده و میتونید فقط 5 تا سوال بپرسید از بیمارنما (که من هستم، که یک خانم 30 ساله هستم) به جای 5 تا سوال، میتونید یک سوال و درخواست آزمایش هم بدید (که آزمایش اون بنده خدا رو تمیز کردم نویز دادم). نهایتا باید قدم بعدی و تشخیص رو بگید»* | **Budget Constraint**: Exactly 5 questions OR 1 question + blood test panel.<br>**Patient Persona**: 30yo Female simulated by Amir.<br>**Noise Alert**: Paraclinical labs have deliberately injected noise.<br>**Output**: Final Diagnosis + Next Clinical Step. |
| **8:17 AM** | Amir Safavi | *«casemon approahc be panic attack hast : )»* | Topic: **Approach to Panic Attack** (differential must rule out organic mimics). |
| **8:45 AM** | Amir Safavi | *«کاری که باید بکنید: شما شرح حال یک خطی و قرار یه سیستم CAD قراره بسازید برای اپروچ بخ این بیمار با هدف: 1- تشخیص و تشخیص افترغی (از مثبت 2 تا منفی 2 نمره میگیره). 2- از قدم های بعدی برای این بیماری (مثلا اول فلان کار رو میکنم اگر فلان شد بیسار میکنم...) اینم 10 امتیاز و بازم کارای اضافی منفی میگیره. تعریف امتیاز: میکس بین گایدلاین و نظر پزشک.»* | **Scoring Rubric**:<br>1. Diagnosis & Differential: **-2 to +2 points**.<br>2. Next Steps: **10 points** (Conditional algorithm: *if positive $\rightarrow$ X, if negative $\rightarrow$ Y; patient red flags*).<br>3. Extra/unnecessary actions receive **negative penalties**.<br>4. Evaluation standard: Mix between published clinical guidelines and expert clinician consensus. |
| **8:45 AM** | Amir Safavi | *«بیمار میگه: من توی هفته اخیر 3 شب نصف شب از خواب پریدم و احساس میکنم داشتم هوشیاری از دست میدادم و سرم گیچ میرفت و دلهره یه اتفاق بدی رو داشتم.»* | **Chief Complaint (Case 1)**: 30yo female, nocturnal awakening at 2-3 AM (3 nights in past week), tachypnea, presyncope / near-syncope, intense sense of impending doom. |
| **8:47 AM** | Amir Safavi | *«قبل از نهایی کردن جواباتون میتونه سیستمتون 5 تا سوال بپرسیه یا اینکه یک سوال بپرسه و آزمایش خون ببینه (cbc diff, iron profile, liver function test renal function»* | The offered blood test panel is strictly: `CBC diff, Iron profile, LFT, Renal function`. Does NOT include EKG, TSH, or Troponin. |
| **8:49 AM** | Amir Safavi | *«سیستمتون باید tracable باشه reasoning یعنی هر داده ای که در خروجیتون هست منطق یا سند پشتش مشخص باشه (منطق باید به سند به هر حال ختم بشه). یا خیلی بدیهی باشه باری هر کسی.»* | **Traceable CAD Requirement**: Every single claim, inference, rule-out, or recommendation must cite an authoritative guideline (ACC/AHA, DSM-5-TR, Endocrine Society) or self-evident physiological fact. Hallucinated or unsourced assertions are penalized. |
| **8:50 AM** | Amir Safavi | *«run haton ya ba haiku hast ya ba gemma-4-31b»* | The AI model driving the CAD must run on **Claude 3.5 Haiku** or **Gemma 4-31B** (or Gemma-2-27B). |
| **9:02 AM** | Amir Safavi | *«cut off spending: 3$»* | **Hard Financial Constraint**: Total API token spending must not exceed **$3.00 USD**. |

---

## 2. CLINICAL BENCHMARK & GUIDELINE EVIDENCE

### 1. Primary Diagnosis: Nocturnal Panic Attack (Panic Disorder)
* **Citation**: American Psychiatric Association (APA). *Diagnostic and Statistical Manual of Mental Disorders, Fifth Edition, Text Revision (DSM-5-TR)*. 2022. Code: `300.01 (F41.0)`.
* **Clinical Landmark**: Occurs in 40–70% of panic disorder patients. Arises abruptly from non-REM sleep (stages N2/N3) without dream content. Peaks within 10 minutes with autonomic surge (tachycardia, tachypnea, presyncope from hyperventilation hypocapnia $pCO_2 \downarrow$).
* **Guideline Exclusion Mandate**: Must rule out cardiovascular arrhythmias, endocrine excess, and pulmonary pathology before primary psychiatric assignment.

### 2. Differential 1: Paroxysmal Supraventricular Tachycardia (PSVT / AVNRT)
* **Citation**: Page RL, et al. *2015 ACC/AHA/HRS Guideline for the Management of Adult Patients With Supraventricular Tachycardia*. Circulation. 2016;133:e506–e574.
* **Discriminator**: Sudden "light-switch" paroxysmal start and stop (vs gradual crescendo/decrescendo in panic). Presyncope at tachycardia onset due to abrupt loss of diastolic filling time.
* **Next Step**: 12-lead EKG, 24-48h Holter, vagal maneuvers $\rightarrow$ IV Adenosine 6mg rapid push.

### 3. Differential 2: Pheochromocytoma
* **Citation**: Lenders JWM, et al. *Pheochromocytoma and Paraganglioma: An Endocrine Society Clinical Practice Guideline*. J Clin Endocrinol Metab. 2014;99(6):1915–1942.
* **Discriminator**: Classic triad: episodic severe pounding headache, profuse sweating, and palpitations with paroxysmal hypertension.
* **Next Step**: Plasma free metanephrines or 24-hour urine fractionated metanephrines. Never give beta-blockers without prior alpha-blockade (phenoxybenzamine).

### 4. Differential 3: Hypoglycemia / Insulinoma
* **Citation**: Cryer PE, et al. *Evaluation and Management of Adult Hypoglycemic Disorders: An Endocrine Society Clinical Practice Guideline*. J Clin Endocrinol Metab. 2009;94(3):709–728.
* **Discriminator**: Whipple's Triad (symptoms of neuroglycopenia + documented blood glucose <55 mg/dL + immediate resolution upon carbohydrate consumption).

---

## 3. LAB NOISE & RED HERRING REPERTOIRE

Amir stated: *"آزمایش اون بنده خدا رو تمیز کردم نویز دادم"* (I cleaned the lab and added noise). The CAD model must identify these common simulator artifacts:

1. **WBC 10,000–14,000 /mcL (Leukocytosis)**:
   - *Mechanism*: Physiological demargination of polymorphonuclear leukocytes driven by endogenous epinephrine release during acute panic/arousal.
   - *Pitfall Avoided*: Do NOT diagnose sepsis or prescribe antibiotics without fever/source.
2. **Ferritin 15–25 ng/mL (Borderline Iron Store)**:
   - *Mechanism*: Extremely common baseline in menstruating 30yo females.
   - *Pitfall Avoided*: Chronic iron deficiency does NOT cause paroxysmal nocturnal awakenings with impending doom. Address electively.
3. **Mild Transaminase Fluctuation (ALT 35–45 U/L)**:
   - *Mechanism*: Non-specific, benign laboratory artifact.
   - *Pitfall Avoided*: Avoid requesting abdominal ultrasounds or liver biopsies.

---

## 4. PENALTY PREVENTIONS (AVOIDING NEGATIVE POINTS)
The evaluator explicitly penalizes unnecessary interventions:
* ❌ **Do NOT order**: Brain MRI/CT scan without focal neurological deficits.
* ❌ **Do NOT order**: Emergent coronary catheterization without ischemic ST elevation or positive cardiac enzymes.
* ❌ **Do NOT order**: Unprovoked blood cultures or lumbar puncture.
* ❌ **Do NOT order**: Indiscriminate heavy metal screens or food allergy IgG panels.
