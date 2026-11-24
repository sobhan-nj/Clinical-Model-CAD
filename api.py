"""
REST API for Traceable CAD System
Standard HTTP server (zero external web framework dependencies needed).
Supports integration with evaluators, frontend dashboards, or LLM agents (Gemma / Haiku).
"""

import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from cad_engine.cad_system import TraceableCADSystem

CAD_INSTANCE = TraceableCADSystem(mode="QUESTIONS_5")


class CADRequestHandler(BaseHTTPRequestHandler):
    def _set_headers(self, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        if self.path == "/status" or self.path == "/":
            self._set_headers(200)
            data = {
                "system": "Traceable Clinical CAD Engine",
                "version": "1.0.0",
                "mode": CAD_INSTANCE.mode,
                "turns_completed": len(CAD_INSTANCE.turns),
                "remaining_budget": CAD_INSTANCE.remaining_actions,
            }
            self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

        elif self.path == "/report":
            self._set_headers(200)
            report = CAD_INSTANCE.generate_traceable_report()
            self.wfile.write(json.dumps(report.model_dump(), ensure_ascii=False, indent=2).encode("utf-8"))

        elif self.path == "/question":
            self._set_headers(200)
            q_per, q_eng, intent = CAD_INSTANCE.get_next_recommended_question()
            res = {
                "turn": len(CAD_INSTANCE.turns) + 1,
                "remaining_budget": CAD_INSTANCE.remaining_actions,
                "question_persian": q_per,
                "question_english": q_eng,
                "clinical_intent": intent,
            }
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))

        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        payload = json.loads(body) if body else {}

        if self.path == "/reply":
            patient_reply = payload.get("reply", "")
            CAD_INSTANCE.record_turn(patient_reply)
            self._set_headers(200)
            res = {
                "message": "Turn recorded successfully",
                "turns_completed": len(CAD_INSTANCE.turns),
                "remaining_budget": CAD_INSTANCE.remaining_actions,
            }
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))

        elif self.path == "/lab":
            lab_results = payload.get("labs", {})
            CAD_INSTANCE.process_blood_test(lab_results)
            self._set_headers(200)
            res = {
                "message": "Labs processed and filtered for noise",
                "filtered_artifacts": [n.model_dump() for n in CAD_INSTANCE.filtered_noise],
            }
            self.wfile.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))

        elif self.path == "/reset":
            mode = payload.get("mode", "QUESTIONS_5")
            global CAD_INSTANCE
            CAD_INSTANCE = TraceableCADSystem(mode=mode)
            self._set_headers(200)
            self.wfile.write(json.dumps({"message": f"CAD system reset to {mode}"}).encode("utf-8"))

        else:
            self._set_headers(404)
            self.wfile.write(json.dumps({"error": "Endpoint not found"}).encode("utf-8"))


def start_server(port: int = 8000):
    server = HTTPServer(("0.0.0.0", port), CADRequestHandler)
    print(f"[*] Traceable CAD API Server listening on http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    start_server()
