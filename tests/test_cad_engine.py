"""
Automated Self-Play, POMDP Belief-State, KB RAG, Mocked OpenRouter Haiku,
Web UI (api.py), and Terminal CLI (run.py) Verification Suite.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock as mock
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cad_engine.engine import ClinicalWorldEngine, format_report_markdown
from cad_engine.kb_retriever import KBRetriever
from cad_engine.llm_client import CostTracker, LLMClient


class TestTraceableCADRebuild(unittest.TestCase):
    def setUp(self):
        self.kb = KBRetriever()

    def test_01_kb_retriever_loads_and_retrieves(self):
        self.assertGreaterEqual(len(self.kb.chunks), 11)
        keys = {c.condition_key for c in self.kb.chunks}
        self.assertIn("HYPERTHYROIDISM", keys)
        self.assertIn("CARDIO_TOX_MIMICS", keys)
        self.assertNotIn("GENERAL_CLINICAL", keys)
        chunks = self.kb.retrieve(["PHEOCHROMOCYTOMA", "PSVT"], query_text="سردرد کوبنده و کلید برق", include_lab_noise=True)
        ret_keys = {c.condition_key for c in chunks}
        self.assertIn("PHEOCHROMOCYTOMA", ret_keys)
        self.assertIn("PSVT", ret_keys)

    def test_02_negation_safety(self):
        engine = ClinicalWorldEngine(llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        engine.get_next_action()
        turn = engine.submit_reply(
            "I have no tingling, no headache, no sweating, no wheezing, and sugar didn't help."
        )
        polarities = {o.feature_id: o.polarity for o in turn.extracted_observations}
        self.assertEqual(polarities.get("perioral_digital_paresthesia"), "ABSENT")
        self.assertEqual(polarities.get("classic_pheo_triad"), "ABSENT")
        self.assertEqual(polarities.get("wheezing_bronchospasm"), "ABSENT")
        self.assertEqual(polarities.get("whipple_sugar_relief"), "ABSENT")

    def test_03_self_play_panic_with_noisy_labs(self):
        engine = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        answers = {
            "Q_SOMATIC_PARESTHESIA_CURVE": "Yes, tingling around lips and fingertips, peaked within 10 minutes.",
            "Q_CARDIAC_SWITCH_AND_HEADACHE": "My heartbeat builds up gradually, not like a switch. No headache or drenching sweats.",
            "Q_ANTICIPATORY_ANXIETY": "Yes, I constantly worry during the daytime about having another attack.",
            "Q_METABOLIC_THYROID_SUGAR": "No, sugar didn't help, and no heat intolerance or weight loss.",
            "Q_CARDIOPULM_PE_ASTHMA": "No chest pain on deep breath, no leg swelling, no wheezing.",
        }
        while True:
            nxt = engine.get_next_action()
            if nxt is None:
                break
            if nxt.action_kind == "EXAM_OR_LAB":
                engine.submit_labs({"WBC": "11.5", "Ferritin": 20, "ALT": 40, "TSH": 1.9, "Glucose": 94}, summary_note="Normal sinus rhythm on ECG")
            else:
                engine.submit_reply(answers.get(nxt.action_id, "No additional symptoms."))

        self.assertLessEqual(engine.actions_taken, 5)
        self.assertEqual(engine.questions_used + engine.tests_used, engine.actions_taken)
        report = engine.generate_final_report()
        self.assertEqual(report.primary_condition_key, "PANIC_DISORDER")

    def test_04_self_play_psvt_mimic_not_biased_to_panic(self):
        engine = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        answers = {
            "Q_SOMATIC_PARESTHESIA_CURVE": "No tingling or numbness around lips.",
            "Q_CARDIAC_SWITCH_AND_HEADACHE": "تپش قلبم مثل کلید برق یهویی شروع و یهویی قطع میشه! سردرد ندارم.",
            "Q_ANTICIPATORY_ANXIETY": "Not worried between spells.",
            "Q_METABOLIC_THYROID_SUGAR": "No weight loss, sugar didn't help.",
            "Q_CARDIOPULM_PE_ASTHMA": "No wheezing, no leg swelling.",
        }
        while True:
            nxt = engine.get_next_action()
            if nxt is None:
                break
            if nxt.action_kind == "EXAM_OR_LAB":
                engine.submit_labs({"WBC": 8500, "TSH": 1.6}, summary_note="ECG shows narrow complex tachycardia / WPW delta wave")
            else:
                engine.submit_reply(answers.get(nxt.action_id, "No."))

        self.assertLessEqual(engine.actions_taken, 5)
        self.assertGreaterEqual(engine.tests_used, 1)
        report = engine.generate_final_report()
        self.assertEqual(report.primary_condition_key, "PSVT")
        self.assertEqual(report.icd10_code, "I47.1")
        tree_text = " ".join(s.action_if_positive for s in report.next_steps_decision_tree)
        self.assertIn("Adenosine", tree_text)

    def test_05_self_play_pheochromocytoma_mimic(self):
        engine = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        while True:
            nxt = engine.get_next_action()
            if nxt is None:
                break
            if nxt.action_kind == "EXAM_OR_LAB":
                engine.submit_labs({"BP": "205/120", "Metanephrines": "elevated", "TSH": 1.5}, summary_note="Sinus tachycardia")
            elif nxt.action_id == "Q_CARDIAC_SWITCH_AND_HEADACHE":
                engine.submit_reply("Gradual heartbeat, severe pounding headache and drenching sweats!")
            else:
                engine.submit_reply("No tingling, no wheezing, no daytime worry, sugar didn't help.")

        self.assertLessEqual(engine.actions_taken, 5)
        self.assertGreaterEqual(engine.tests_used, 1)
        report = engine.generate_final_report()
        self.assertEqual(report.primary_condition_key, "PHEOCHROMOCYTOMA")
        tree_text = " ".join(s.action_if_positive + s.guideline_basis for s in report.next_steps_decision_tree)
        self.assertIn("alpha", tree_text.lower())
        self.assertTrue(any("beta-blocker" in a.lower() for a in report.unnecessary_actions_avoided))

    def test_10_evsi_mixes_questions_and_tests_and_enforces_5_cap(self):
        # 1) Penalty gate: low-prob specialized tests stay gated out when clinical features point away
        eng_gate = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        eng_gate.get_next_action()
        eng_gate.submit_reply("Gradual heartbeat, no headache, no sweating, tingling around lips.")
        cand_ids = {a.action_id for a in eng_gate._candidate_actions()}
        self.assertNotIn("TEST_METANEPHRINES", cand_ids)
        self.assertNotIn("TEST_DDIMER_PE", cand_ids)
        self.assertNotIn("TEST_SPIROMETRY_PEF", cand_ids)

        # 2) Up to 5 specific tests max (0Q + 5T) strictly capped at 5
        eng_5t = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        for i in range(5):
            eng_5t.submit_labs({"WBC": 11500, "Ferritin": 20, "ALT": 40}, summary_note=f"Test batch {i+1}")
        self.assertEqual(eng_5t.tests_used, 5)
        self.assertEqual(eng_5t.questions_used, 0)
        self.assertEqual(eng_5t.remaining_actions, 0)
        with self.assertRaises(ValueError):
            eng_5t.submit_labs({"TSH": 1.8})

    def test_11_comma_numbers_and_llm_retry_and_error_surfacing(self):
        # 1) Comma-formatted labs: "WBC 11,500, D-dimer 1,200"
        eng = ClinicalWorldEngine(llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        eng.get_next_action()
        eng.submit_reply("WBC 11,500, D-dimer 1,200")
        self.assertIn("WBC", eng.noise_artifacts)
        self.assertEqual(eng.observations["lab_pe_ddimer_positive"].polarity, "PRESENT")

        # 2) LLM 429 retry succeeds on 2nd attempt; 401 surfaces last_llm_error cleanly
        tracker = CostTracker(max_budget_usd=3.00)
        client = LLMClient(provider="openrouter", model_name="anthropic/claude-3.5-haiku", api_key="sk-or-test", tracker=tracker)
        eng_live = ClinicalWorldEngine(llm_client=client, kb_retriever=self.kb)

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
            def read(self):
                return json.dumps(self._payload).encode("utf-8")
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        attempts = {"n": 0}
        def retry_urlopen(req, timeout=45):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Rate limit", {}, None)
            return FakeResp({
                "choices": [{"message": {"content": json.dumps({
                    "action_kind": "QUESTION",
                    "question_en": "Do you experience perioral tingling during the spell?",
                    "reason": "Assess hyperventilation hypocapnia.",
                    "guideline_citation": "DSM-5-TR",
                })}}],
                "usage": None,
            })

        with mock.patch("urllib.request.urlopen", side_effect=retry_urlopen), mock.patch("time.sleep"):
            t1 = eng_live.get_next_action()
            self.assertEqual(attempts["n"], 2)
            self.assertIsNone(eng_live.last_llm_error)
            self.assertIn("tingling", t1.question_english.lower())

        # Now test 401 error surfacing
        eng_err = ClinicalWorldEngine(llm_client=client, kb_retriever=self.kb)
        def fail_401(req, timeout=45):
            raise urllib.error.HTTPError(req.full_url, 401, "Invalid key", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=fail_401):
            eng_err.get_next_action()
            self.assertIsNotNone(eng_err.last_llm_error)
            self.assertIn("401", eng_err.last_llm_error)

    def test_12_gemma_system_prompt_folding(self):
        tracker = CostTracker(max_budget_usd=3.00)
        gemma = LLMClient(provider="openrouter", model_name="google/gemma-4-31b-it", api_key="sk-or-test", tracker=tracker)
        captured_bodies = []

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
            def read(self):
                return json.dumps(self._payload).encode("utf-8")
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        def gemma_urlopen(req, timeout=45):
            body = json.loads(req.data.decode("utf-8"))
            captured_bodies.append(body)
            return FakeResp({
                "choices": [{"message": {"content": '{"action_kind":"QUESTION","question_en":"Any chest pain?","reason":"Rule out SCAD/PE."}'}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 60},
            })

        with mock.patch("urllib.request.urlopen", side_effect=gemma_urlopen):
            out = gemma.complete_json("System rules here", "User prompt here")
            self.assertIsNotNone(out)
            msgs = captured_bodies[0]["messages"]
            self.assertTrue(all(m["role"] != "system" for m in msgs))
            self.assertIn("System rules here", msgs[0]["content"])
            self.assertIn("User prompt here", msgs[0]["content"])

    def test_06_self_play_hypoglycemia_whipple(self):
        engine = ClinicalWorldEngine(budget_mode="QUESTION_AND_LABS", llm_client=LLMClient(provider="fallback"), kb_retriever=self.kb)
        q1 = engine.get_next_action()
        self.assertIsNotNone(q1)
        engine.submit_reply("No tingling, symptoms resolved promptly after eating sugar and drinking juice.")
        q2 = engine.get_next_action()
        self.assertIsNotNone(q2)
        self.assertEqual(q2.action_kind, "EXAM_OR_LAB")
        engine.submit_labs({"Glucose": 44, "WBC": 11200, "Ferritin": 18, "ALT": 39})
        self.assertEqual(engine.remaining_actions, 0)
        report = engine.generate_final_report()
        self.assertEqual(report.primary_condition_key, "HYPOGLYCEMIA")

    def test_07_mocked_openrouter_haiku_and_cost_cap(self):
        tracker = CostTracker(max_budget_usd=3.00)
        client = LLMClient(provider="openrouter", model_name="anthropic/claude-3.5-haiku", api_key="sk-or-test", tracker=tracker)
        engine = ClinicalWorldEngine(budget_mode="ADAPTIVE_5", llm_client=client, kb_retriever=self.kb)

        captured_urls = []
        captured_models = []

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload
            def read(self):
                return json.dumps(self._payload).encode("utf-8")
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass

        def fake_urlopen(req, timeout=35):
            captured_urls.append(req.full_url)
            body = json.loads(req.data.decode("utf-8"))
            captured_models.append(body["model"])
            sys_msg = body["messages"][0]["content"]
            user_msg = body["messages"][-1]["content"]

            if "autonomous Clinical Computer-Aided Diagnosis" in sys_msg:
                # Verify live LLM path does NOT inject hardcoded EVSI script / ALLOWED CANDIDATE ACTIONS
                self.assertNotIn("ALLOWED CANDIDATE ACTIONS", user_msg)
                self.assertNotIn("EVSI-RECOMMENDED ACTION", user_msg)
                content = json.dumps({
                    "action_kind": "QUESTION",
                    "question_en": "Do you wake up fully alert with tingling around your lips and fingertips?",
                    "reason": "Evaluate DSM-5-TR nocturnal panic criteria and hyperventilation hypocapnia vs NREM sleep terrors.",
                    "guideline_citation": "APA DSM-5-TR (2022) Panic Disorder 300.01",
                })
            elif "clinical NLP sensor" in sys_msg:
                content = json.dumps({
                    "observations": [
                        {"feature_id": "perioral_digital_paresthesia", "polarity": "PRESENT", "excerpt": "tingling around lips"}
                    ],
                    "labs": {"WBC": 11500, "Ferritin": 20, "ALT": 40},
                })
            else:
                content = json.dumps({
                    "primary_diagnosis": "Nocturnal Panic Attack (Panic Disorder)",
                    "icd10_code": "F41.0 / DSM-5-TR 300.01",
                    "confidence": 0.88,
                    "primary_rationale": [
                        "Perioral paresthesias and abrupt nocturnal awakening meet DSM-5-TR panic criteria.",
                        "WBC 11500, Ferritin 20, and ALT 40 classified as synthetic/stress noise.",
                    ],
                    "decision_tree": [
                        {
                            "step_title": "12-Lead ECG & Holter Exclusion",
                            "action": "Obtain baseline 12-lead ECG and 24-48h Holter monitor.",
                            "condition_if_positive": "SVT or delta wave detected",
                            "action_if_positive": "Cardiology referral; modified Valsalva / Adenosine [2015 ACC/AHA SVT].",
                            "condition_if_negative": "Normal sinus rhythm",
                            "action_if_negative": "Proceed to panic disorder management [2017 ACC/AHA Syncope].",
                            "guideline_basis": "2017 ACC/AHA Syncope + 2015 ACC/AHA SVT Guidelines",
                        }
                    ],
                    "unnecessary_actions_avoided": [
                        "AVOIDED: Empiric antibiotics for catecholamine stress leukocytosis (WBC 11.5k).",
                    ],
                    "clinical_synthesis": "Synthesized clinical note grounded in DSM-5-TR and 2017 ACC/AHA Syncope guidelines.",
                })

            return FakeResp({
                "id": "gen-mock",
                "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 180, "cost": 0.00144},
            })

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            nxt = engine.get_next_action()
            self.assertIn("tingling", nxt.question_english.lower())
            turn = engine.submit_reply("Yes, tingling around lips and WBC 11500, Ferritin 20, ALT 40")
            self.assertEqual(turn.extracted_observations[0].polarity, "PRESENT")
            self.assertIn("WBC", engine.noise_artifacts)
            rep = engine.generate_final_report()
            self.assertIn("DSM-5-TR", rep.llm_synthesis_notes)

        self.assertTrue(all(u == "https://openrouter.ai/api/v1/chat/completions" for u in captured_urls))
        self.assertTrue(all(m == "anthropic/claude-3.5-haiku" for m in captured_models))
        self.assertAlmostEqual(tracker.total_cost_usd, 0.00144 * 3, places=6)

        # Verify budget cutoff stops live calls cleanly
        tracker.record_usage("anthropic/claude-3.5-haiku", 0, 0, reported_cost_usd=3.00)
        self.assertTrue(tracker.budget_exhausted())
        self.assertIsNone(client.chat("sys", [{"role": "user", "content": "hi"}]))

    def test_08_web_api_end_to_end(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        srv = subprocess.Popen(
            [sys.executable, "-c", "import api; api.start_server(8097)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            time.sleep(1.0)
            with opener.open("http://127.0.0.1:8097/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode("utf-8")
                self.assertIn("OpenRouter", html)

            # Configure session
            req_cfg = urllib.request.Request(
                "http://127.0.0.1:8097/configure",
                data=json.dumps({
                    "provider": "fallback",
                    "case_id": "CASE_1",
                    "budget_mode": "QUESTION_AND_LABS",
                    "reset_cost": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_cfg, timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["max_actions"], 2)

            with opener.open("http://127.0.0.1:8097/question", timeout=5) as r:
                q1 = json.loads(r.read().decode("utf-8"))
                self.assertFalse(q1["concluded"])

            req_rep = urllib.request.Request(
                "http://127.0.0.1:8097/reply",
                data=json.dumps({"reply": "Yes, tingling around lips and peaked in 10 min."}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_rep, timeout=5) as r:
                ans = json.loads(r.read().decode("utf-8"))
                self.assertEqual(ans["remaining_actions"], 1)

            req_lab = urllib.request.Request(
                "http://127.0.0.1:8097/lab",
                data=json.dumps({"labs": {"WBC": "11.5", "Ferritin": 20, "ALT": 40}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req_lab, timeout=5) as r:
                lab_res = json.loads(r.read().decode("utf-8"))
                self.assertTrue(lab_res["concluded"])
                self.assertEqual(len(lab_res["filtered_noise"]), 3)

            with opener.open("http://127.0.0.1:8097/report", timeout=5) as r:
                rep_res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(rep_res["report"]["primary_condition_key"], "PANIC_DISORDER")
                self.assertIn("FINAL TRACEABLE CAD CLINICAL REPORT", rep_res["markdown"])

            # Malformed JSON returns 400 cleanly
            bad_req = urllib.request.Request(
                "http://127.0.0.1:8097/reply",
                data=b"{bad json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            srv.terminate()
            srv.wait(timeout=5)
            if srv.stdout:
                srv.stdout.close()
            if srv.stderr:
                srv.stderr.close()

    def test_09_terminal_cli_end_to_end(self):
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = os.environ.copy()
        env["PYTHONPATH"] = root_dir
        with tempfile.TemporaryDirectory() as tmpdir:
            # Choice 4 (No-Key Fallback), Enter for Case 1, then clinical replies + inline labs
            stdin_data = (
                "4\n"
                "\n"
                "Gradual heartbeat, no headache, no drenching sweat.\n"
                "Yes tingling around lips, peaked in 10 minutes, constant daytime worry.\n"
                "WBC 11500, Ferritin 20, ALT 40, TSH 1.8, normal sinus ECG\n"
                "No sugar relief, no heat intolerance, no weight loss.\n"
                "No chest pain, no wheezing.\n"
            )
            proc = subprocess.run(
                [sys.executable, os.path.join(root_dir, "run.py")],
                input=stdin_data,
                text=True,
                capture_output=True,
                cwd=tmpdir,
                env=env,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            md_path = os.path.join(tmpdir, "final_cad_report.md")
            json_path = os.path.join(tmpdir, "final_cad_report.json")
            reports_dir = os.path.join(tmpdir, "reports")
            self.assertTrue(os.path.exists(md_path))
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.isdir(reports_dir))
            self.assertGreaterEqual(len(os.listdir(reports_dir)), 2)
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["primary_condition_key"], "PANIC_DISORDER")
            self.assertEqual(len(data["filtered_lab_noise"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
