"""
Unified Local Web Dashboard & REST API for the Traceable Clinical CAD Engine.
Zero external web dependencies (Python stdlib http.server).
Powered by the exact same ClinicalWorldEngine + KBRetriever + OpenRouter LLMClient as run.py.
Serves at http://localhost:8000/
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from cad_engine.engine import ClinicalWorldEngine, format_report_markdown
from cad_engine.kb_retriever import KBRetriever
from cad_engine.llm_client import CostTracker, LLMClient
from cad_engine.protocols import CASE_PRESETS, CONDITIONS


def _load_env_defaults():
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env_defaults()

SHARED_KB = KBRetriever()
ENGINE_LOCK = threading.Lock()
SESSION_TRACKER = CostTracker(max_budget_usd=3.00)
SESSION_CLIENT = LLMClient(
    provider=os.getenv("LLM_PROVIDER", "fallback"),
    model_name=os.getenv("LLM_MODEL", "anthropic/claude-3.5-haiku"),
    api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or "",
    tracker=SESSION_TRACKER,
)
CAD_ENGINE = ClinicalWorldEngine(
    case_id="CASE_1",
    budget_mode="ADAPTIVE_5",
    llm_client=SESSION_CLIENT,
    kb_retriever=SHARED_KB,
    require_live_llm=True,
)


HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Traceable Clinical CAD Engine | Clinical World Model</title>
    <style>
        :root {
            --primary: #2563eb;
            --primary-light: #60a5fa;
            --bg: #0b1120;
            --card: #131c31;
            --panel: #0f172a;
            --text: #f1f5f9;
            --muted: #94a3b8;
            --border: #26334d;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
        body { background: var(--bg); color: var(--text); padding: 18px; line-height: 1.55; }
        .container { max-width: 1220px; margin: 0 auto; display: grid; grid-template-columns: 1fr 370px; gap: 18px; }
        @media (max-width: 960px) { .container { grid-template-columns: 1fr; } }
        header { grid-column: 1 / -1; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
        .badges { display: flex; flex-wrap: wrap; gap: 8px; }
        .badge { padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; border: 1px solid var(--border); color: #cbd5e1; }
        .badge-cost { background: #064e3b; border-color: #059669; color: #6ee7b7; }
        .badge-turn { background: #1e3a8a; border-color: #3b82f6; color: #bfdbfe; }
        .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }
        h2 { font-size: 16px; margin-bottom: 12px; color: var(--primary-light); }
        .setup-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
        label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
        input, select, textarea { width: 100%; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; color: var(--text); font-size: 13px; outline: none; }
        input:focus, select:focus, textarea:focus { border-color: var(--primary-light); }
        button { background: var(--primary); color: #fff; border: none; border-radius: 8px; padding: 9px 15px; font-size: 13px; font-weight: 600; cursor: pointer; transition: 0.15s; white-space: nowrap; }
        button:hover { opacity: 0.92; }
        button:disabled { opacity: 0.45; cursor: not-allowed; }
        .btn-success { background: var(--success); }
        .btn-warning { background: #d97706; }
        .btn-secondary { background: #334155; }
        .chat-box { height: 390px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; padding: 8px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; }
        .msg { padding: 11px 14px; border-radius: 10px; max-width: 88%; font-size: 13.5px; }
        .msg-doctor { background: #172554; border: 1px solid #1d4ed8; align-self: flex-start; }
        .msg-exam { background: #3b2307; border: 1px solid #d97706; align-self: flex-start; }
        .msg-patient { background: #1e293b; border: 1px solid #334155; align-self: flex-end; }
        .msg-system { background: #0f2922; border: 1px solid #059669; align-self: center; max-width: 96%; font-size: 12.5px; }
        .msg-meta { font-size: 11px; color: var(--muted); margin-bottom: 5px; }
        .reason-tag { color: #93c5fd; font-size: 12.5px; }
        .input-row { display: flex; gap: 8px; margin-top: 12px; }
        .lab-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 8px; }
        @media (max-width: 650px) { .lab-grid { grid-template-columns: repeat(2, 1fr); } }
        .prob-item { margin-bottom: 9px; }
        .prob-label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; }
        .bar-bg { background: var(--panel); border-radius: 6px; height: 9px; overflow: hidden; border: 1px solid var(--border); }
        .bar-fill { background: var(--primary-light); height: 100%; transition: width 0.3s; }
        .pill-list { display: flex; flex-direction: column; gap: 6px; font-size: 12px; }
        .pill { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; }
        .report-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-top: 10px; font-size: 13px; }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }
        th, td { border: 1px solid var(--border); padding: 6px 8px; text-align: left; }
        th { background: #1e293b; }
    </style>
</head>
<body>
<div class="container">
    <header>
        <div>
            <h1 style="font-size:19px;">Traceable Clinical CAD Engine <span style="font-size:12px;color:var(--primary-light);">(OpenRouter LLM + POMDP + KB RAG)</span></h1>
            <div id="case-subtitle" style="font-size:12px;color:var(--muted);">Loading...</div>
        </div>
        <div class="badges">
            <span class="badge badge-turn" id="turn-badge">Q: 0 | Tests: 0 | Remaining: 5/5</span>
            <span class="badge" id="model-badge">Engine: No-Key Fallback</span>
            <span class="badge badge-cost" id="cost-badge">Tokens: 0 | $0.00000 / $3.00</span>
        </div>
    </header>

    <section class="card" style="grid-column: 1 / -1;">
        <h2>1. Model, OpenRouter API Key &amp; Case Setup (Max 5 Sequential Actions)</h2>
        <div class="setup-grid">
            <div>
                <label>OpenRouter / Anthropic API Key (Required)</label>
                <input type="password" id="api-key" placeholder="sk-or-v1-... (paste your OpenRouter API key)">
            </div>
            <div>
                <label>LLM Model (Default: Claude 3.5 Haiku via OpenRouter)</label>
                <select id="provider-model">
                    <option value="openrouter|anthropic/claude-3.5-haiku">Claude 3.5 Haiku (OpenRouter) [Default]</option>
                    <option value="openrouter|google/gemma-4-31b-it">Gemma 4-31B (OpenRouter)</option>
                    <option value="openrouter|google/gemma-2-27b-it">Gemma 2-27B (OpenRouter)</option>
                    <option value="anthropic|claude-3-5-haiku-20241022">Claude 3.5 Haiku (Direct Anthropic)</option>
                </select>
            </div>
            <div>
                <label>Clinical Case</label>
                <select id="case-select" onchange="toggleCustomCase()">
                    <option value="CASE_1">Case 1 (Hardcoded): 30yo F nocturnal waking, tachypnea, presyncope, doom</option>
                    <option value="CASE_2_TEMPLATE">Case 2 / Custom Vignette</option>
                    <option value="CASE_3_TEMPLATE">Case 3 / Custom Vignette</option>
                </select>
            </div>
        </div>
        <div id="custom-case-wrap" style="display:none; margin-top:10px;">
            <label>Custom Chief Complaint</label>
            <input type="text" id="custom-presentation" placeholder="e.g., 30yo female with abrupt light-switch palpitations and presyncope...">
        </div>
        <div style="margin-top:12px; display:flex; gap:8px; flex-wrap:wrap;">
            <button onclick="applyConfig(false)">Apply &amp; Start Session</button>
            <button class="btn-secondary" onclick="applyConfig(true)">Reset Session &amp; Spend Counter</button>
        </div>
    </section>

    <main>
        <div id="error-banner" class="card" style="display:none; background:#450a0a; border-color:#ef4444; color:#fecaca; font-size:13px;"></div>
        <div class="card">
            <h2>2. Sequential Clinical Interview (Up to 5 Questions / Specific Tests) <span id="busy-badge" style="font-size:12px;color:#fbbf24;display:none;">[Thinking...]</span></h2>
            <div class="chat-box" id="chat"></div>

            <div class="input-row">
                <input type="text" id="patient-reply" placeholder="Enter patient reply or test result..." onkeypress="if(event.key==='Enter') sendReply()">
                <button id="send-btn" onclick="sendReply()">Send Reply</button>
                <button class="btn-warning" onclick="toggleLabDrawer()">Enter Lab / Exam Panel</button>
                <button class="btn-success" onclick="finishAndReport()">Final Report</button>
            </div>

            <div id="lab-drawer" style="display:none; margin-top:12px; padding:12px; background:var(--panel); border:1px solid var(--border); border-radius:10px;">
                <div style="font-size:12px; color:#fbbf24; margin-bottom:6px;">Submit Lab / Exam Results (Synthetic Stress Noise Filter Active):</div>
                <div class="lab-grid">
                    <div><label>WBC (/mcL or x10^3)</label><input id="lab-wbc" placeholder="11500"></div>
                    <div><label>Ferritin (ng/mL)</label><input id="lab-ferritin" placeholder="20"></div>
                    <div><label>ALT (U/L)</label><input id="lab-alt" placeholder="40"></div>
                    <div><label>TSH (mIU/L)</label><input id="lab-tsh" placeholder="1.8"></div>
                    <div><label>Glucose (mg/dL)</label><input id="lab-glu" placeholder="95"></div>
                    <div><label>D-dimer (ng/mL)</label><input id="lab-ddimer" placeholder=""></div>
                    <div><label>BP (mmHg)</label><input id="lab-bp" placeholder="120/80"></div>
                    <div><label>Metanephrines</label><input id="lab-meta" placeholder="normal / elevated"></div>
                </div>
                <div style="margin-top:8px; display:flex; gap:8px;">
                    <input id="lab-extra" placeholder="K+ / pH / Hb / Cr (e.g., K: 3.4, pH: 7.47)" style="max-width:250px;">
                    <input id="lab-notes" placeholder="ECG, spirometry, or physical exam notes (e.g., Normal sinus rhythm)">
                    <button class="btn-warning" onclick="submitLabPanel()">Submit Results</button>
                </div>
            </div>
        </div>

        <div class="card" id="report-card" style="display:none;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <h2 style="margin-bottom:0;">3. Final Traceable CAD Report</h2>
                <button class="btn-secondary" onclick="downloadMarkdown()">Download Markdown</button>
            </div>
            <div id="report-content"></div>
        </div>
    </main>

    <aside>
        <div class="card">
            <h2>Bayesian Belief State (POMDP)</h2>
            <div id="diff-list"></div>
        </div>

        <div class="card">
            <h2>Extracted Observations &amp; Noise Filter</h2>
            <div class="pill-list" id="obs-list">
                <div style="color:var(--muted); font-size:12px;">No observations recorded yet.</div>
            </div>
        </div>

        <div class="card">
            <h2>Retrieved Guideline Context (RAG)</h2>
            <div class="pill-list" id="kb-list">
                <div style="color:var(--muted); font-size:12px;">Waiting for session start...</div>
            </div>
        </div>
    </aside>
</div>

<script>
    let lastMarkdownReport = "";

    function esc(str) {
        const div = document.createElement('div');
        div.innerText = str == null ? '' : String(str);
        return div.innerHTML;
    }

    function toggleCustomCase() {
        const val = document.getElementById('case-select').value;
        document.getElementById('custom-case-wrap').style.display = val === 'CASE_1' ? 'none' : 'block';
    }

    function toggleLabDrawer() {
        const el = document.getElementById('lab-drawer');
        el.style.display = el.style.display === 'none' ? 'block' : 'none';
    }

    async function refreshStatus() {
        const res = await fetch('/status');
        const st = await res.json();
        document.getElementById('case-subtitle').innerText = st.case_title;
        document.getElementById('turn-badge').innerText = `Q: ${st.questions_used} | Tests: ${st.tests_used} | Remaining: ${st.remaining_actions}/${st.max_actions}`;
        document.getElementById('model-badge').innerText = `Engine: ${st.active_model}`;
        document.getElementById('cost-badge').innerText = `Tokens: ${st.cost.total_tokens} | $${Number(st.cost.total_cost_usd).toFixed(5)} / $${st.cost.budget_limit_usd.toFixed(2)}`;
        const keyInput = document.getElementById('api-key');
        if (st.has_server_key && !keyInput.value) {
            keyInput.placeholder = 'Using server/.env key (enter here to override)';
        }
        const errBox = document.getElementById('error-banner');
        if (st.last_llm_error) {
            errBox.style.display = 'block';
            errBox.innerText = 'LLM API Warning (fell back for this step): ' + st.last_llm_error;
        } else {
            errBox.style.display = 'none';
        }
        renderBeliefs(st.beliefs);
        renderObservations(st.observations, st.noise_artifacts);
    }

    function setBusy(isBusy) {
        document.getElementById('busy-badge').style.display = isBusy ? 'inline' : 'none';
        document.getElementById('send-btn').disabled = isBusy;
        document.getElementById('patient-reply').disabled = isBusy;
    }

    function renderBeliefs(beliefs) {
        const list = document.getElementById('diff-list');
        list.innerHTML = '';
        const entries = Object.entries(beliefs || {}).sort((a, b) => b[1] - a[1]);
        for (const [name, p] of entries) {
            const pct = Math.round(p * 100);
            list.innerHTML += `
                <div class="prob-item">
                    <div class="prob-label"><span>${esc(name)}</span><span>${pct}%</span></div>
                    <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
                </div>`;
        }
    }

    function renderObservations(obsList, noiseList) {
        const box = document.getElementById('obs-list');
        box.innerHTML = '';
        if ((!obsList || !obsList.length) && (!noiseList || !noiseList.length)) {
            box.innerHTML = '<div style="color:var(--muted);font-size:12px;">No observations recorded yet.</div>';
            return;
        }
        (obsList || []).forEach(o => {
            const color = o.polarity === 'PRESENT' ? '#34d399' : (o.polarity === 'ABSENT' ? '#f87171' : '#94a3b8');
            box.innerHTML += `<div class="pill"><b style="color:${color}">[${esc(o.polarity)}]</b> ${esc(o.feature_label)}<br><small style="color:var(--muted)">${esc(o.guideline_ref)}</small></div>`;
        });
        (noiseList || []).forEach(n => {
            box.innerHTML += `<div class="pill" style="border-color:#d97706"><b style="color:#fbbf24">[NOISE FILTERED]</b> ${esc(n.parameter)}: ${esc(n.observed_value)}<br><small style="color:var(--muted)">${esc(n.clinical_action)}</small></div>`;
        });
    }

    function renderKBRefs(refs) {
        const box = document.getElementById('kb-list');
        box.innerHTML = (refs || []).map(r => `<div class="pill">${esc(r)}</div>`).join('') || '<div class="pill">CLINICAL_GUIDELINES_KB.md</div>';
    }

    function appendDoctorTurn(turn) {
        const chat = document.getElementById('chat');
        const div = document.createElement('div');
        div.className = turn.action_kind === 'EXAM_OR_LAB' ? 'msg msg-exam' : 'msg msg-doctor';
        const kindLabel = turn.action_kind === 'EXAM_OR_LAB' ? 'EXAM / TEST REQUEST' : 'CLINICAL QUESTION';
        div.innerHTML = `
            <div class="msg-meta">Turn ${esc(turn.turn_index)} (${kindLabel} | ${esc(turn.action_id)})</div>
            <div>${esc(turn.question_english)} <span class="reason-tag">(Reason: ${esc(turn.clinical_objective)})</span></div>
        `;
        chat.appendChild(div);
        chat.scrollTop = chat.scrollHeight;
        renderKBRefs(turn.guideline_refs);
        if (turn.action_kind === 'EXAM_OR_LAB') {
            document.getElementById('lab-drawer').style.display = 'block';
        }
    }

    async function loadNextQuestion() {
        setBusy(true);
        try {
            const res = await fetch('/question');
            const data = await res.json();
            await refreshStatus();
            if (!res.ok) {
                const errBox = document.getElementById('error-banner');
                errBox.style.display = 'block';
                errBox.innerText = data.error || 'LLM API call failed.';
                document.getElementById('send-btn').disabled = true;
                return;
            }
            if (data.requires_api_key) {
                const chat = document.getElementById('chat');
                chat.innerHTML += `<div class="msg msg-system"><b>API Key Required:</b> Enter your OpenRouter API key (for Claude 3.5 Haiku or Gemma) above and click <b>Apply &amp; Start Session</b> to begin.</div>`;
                document.getElementById('send-btn').disabled = true;
                return;
            }
            if (data.concluded || !data.turn) {
                document.getElementById('send-btn').disabled = true;
                await finishAndReport();
                return;
            }
            appendDoctorTurn(data.turn);
            if (document.getElementById('report-card').style.display === 'none') {
                setBusy(false);
            }
        } finally {
            document.getElementById('busy-badge').style.display = 'none';
        }
    }

    async function applyConfig(resetCost) {
        const [provider, model] = document.getElementById('provider-model').value.split('|');
        const apiKey = document.getElementById('api-key').value.trim();
        const caseId = document.getElementById('case-select').value;
        const customPres = document.getElementById('custom-presentation').value.trim();

        setBusy(true);
        try {
            const res = await fetch('/configure', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    provider: provider,
                    model_name: model,
                    api_key: apiKey,
                    case_id: caseId,
                    custom_presentation: customPres || null,
                    budget_mode: 'ADAPTIVE_5',
                    reset_cost: resetCost
                })
            });
            const data = await res.json();
            document.getElementById('chat').innerHTML = `<div class="msg msg-system"><b>Initial Presentation:</b> ${esc(data.presentation)}</div>`;
            document.getElementById('report-card').style.display = 'none';
            await loadNextQuestion();
        } finally {
            setBusy(false);
        }
    }

    async function sendReply() {
        const input = document.getElementById('patient-reply');
        const text = input.value.trim();
        if (!text) return;
        const chat = document.getElementById('chat');
        const pdiv = document.createElement('div');
        pdiv.className = 'msg msg-patient';
        pdiv.innerHTML = `<div class="msg-meta">Patient (Amir)</div><div>${esc(text)}</div>`;
        chat.appendChild(pdiv);
        input.value = '';
        chat.scrollTop = chat.scrollHeight;

        setBusy(true);
        try {
            const res = await fetch('/reply', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({reply: text})
            });
            const data = await res.json();
            if (!res.ok) {
                alert(data.error || 'Error submitting reply');
                setBusy(false);
                return;
            }
            if (data.concluded) {
                await refreshStatus();
                await finishAndReport();
            } else {
                await loadNextQuestion();
            }
        } catch (err) {
            alert('Request failed: ' + err);
            setBusy(false);
        }
    }

    async function submitLabPanel() {
        const labs = {};
        const map = {
            WBC: 'lab-wbc', Ferritin: 'lab-ferritin', ALT: 'lab-alt',
            TSH: 'lab-tsh', Glucose: 'lab-glu', D_dimer: 'lab-ddimer',
            BP: 'lab-bp', Metanephrines: 'lab-meta'
        };
        for (const [k, id] of Object.entries(map)) {
            const v = document.getElementById(id).value.trim();
            if (v) labs[k] = v;
        }
        const extra = document.getElementById('lab-extra').value.trim();
        const notes = document.getElementById('lab-notes').value.trim();
        const summary = [Object.entries(labs).map(([k,v]) => `${k}=${v}`).join(', '), extra, notes].filter(Boolean).join(' | ');
        if (!summary) return;

        const chat = document.getElementById('chat');
        const pdiv = document.createElement('div');
        pdiv.className = 'msg msg-patient';
        pdiv.innerHTML = `<div class="msg-meta">Lab / Exam Results</div><div>${esc(summary)}</div>`;
        chat.appendChild(pdiv);

        setBusy(true);
        try {
            const res = await fetch('/lab', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({labs: labs, notes: summary})
            });
            const data = await res.json();
            if (!res.ok) {
                alert(data.error || 'Error submitting lab results');
                setBusy(false);
                return;
            }
            for (const id of [...Object.values(map), 'lab-extra', 'lab-notes']) {
                document.getElementById(id).value = '';
            }
            document.getElementById('lab-drawer').style.display = 'none';
            if (data.concluded) {
                await refreshStatus();
                await finishAndReport();
            } else {
                await loadNextQuestion();
            }
        } catch (err) {
            alert('Lab submit failed: ' + err);
            setBusy(false);
        }
    }

    async function finishAndReport() {
        const res = await fetch('/report');
        const data = await res.json();
        const r = data.report;
        lastMarkdownReport = data.markdown || '';
        const card = document.getElementById('report-card');
        card.style.display = 'block';

        const diffRows = r.differential_diagnoses.map((d, i) => `
            <tr>
                <td>${i + 1}</td>
                <td>${esc(d.condition_name)}<br><small style="color:var(--muted)">${esc(d.icd10_code)}</small></td>
                <td>${(d.probability * 100).toFixed(1)}%</td>
                <td>${esc(d.status)}</td>
                <td><small>${esc(d.guideline_citation)}</small></td>
            </tr>`).join('');

        const noiseHtml = r.filtered_lab_noise.length
            ? r.filtered_lab_noise.map(n => `<li><b>${esc(n.parameter)} (${esc(n.observed_value)})</b> [${esc(n.classification)}]: ${esc(n.mechanism)} -> <i>${esc(n.clinical_action)}</i></li>`).join('')
            : '<li>No synthetic lab noise artifacts recorded.</li>';

        const treeHtml = r.next_steps_decision_tree.map(s => `
            <li style="margin-bottom:10px;">
                <b>${esc(s.step_title)}</b>: ${esc(s.action)}<br>
                <span style="color:#34d399">If Positive (${esc(s.condition_if_positive)}):</span> ${esc(s.action_if_positive)}<br>
                <span style="color:#f87171">If Negative (${esc(s.condition_if_negative)}):</span> ${esc(s.action_if_negative)}<br>
                <small style="color:var(--muted)">Guideline: ${esc(s.guideline_basis)}</small>
            </li>`).join('');

        document.getElementById('report-content').innerHTML = `
            <div class="report-box">
                <h3 style="color:#60a5fa;">Primary Diagnosis: ${esc(r.primary_diagnosis)} (${esc(r.icd10_code)}) — Confidence ${(r.confidence * 100).toFixed(1)}%</h3>
                <ul style="margin:8px 18px;">${r.primary_rationale.map(x => `<li>${esc(x)}</li>`).join('')}</ul>
                ${r.llm_synthesis_notes ? `<div style="margin-top:8px;padding:8px;background:#131c31;border-radius:6px;"><b>Clinical Synthesis:</b><br>${esc(r.llm_synthesis_notes)}</div>` : ''}
            </div>
            <div class="report-box">
                <h3>Ranked Differential Diagnoses</h3>
                <table><thead><tr><th>#</th><th>Condition</th><th>Probability</th><th>Status</th><th>Guideline</th></tr></thead><tbody>${diffRows}</tbody></table>
            </div>
            <div class="report-box">
                <h3>Synthetic Lab Noise Filter</h3>
                <ul style="margin:8px 18px;">${noiseHtml}</ul>
            </div>
            <div class="report-box">
                <h3>Conditional Next Steps Decision Tree (10 pts)</h3>
                <ol style="margin:8px 18px;">${treeHtml}</ol>
            </div>
            <div class="report-box">
                <h3>Patient Red Flags &amp; Avoided Interventions</h3>
                <p style="color:#fca5a5;"><b>Immediate Action:</b> ${esc(r.patient_safety_net.immediate_patient_action)}</p>
                <ul style="margin:6px 18px;">${r.patient_safety_net.red_flag_symptoms.map(x => `<li>${esc(x)}</li>`).join('')}</ul>
                <p style="margin-top:8px;"><b>Inappropriate Actions Avoided:</b></p>
                <ul style="margin:6px 18px;">${r.unnecessary_actions_avoided.map(x => `<li>${esc(x)}</li>`).join('')}</ul>
            </div>
        `;
        await refreshStatus();
        card.scrollIntoView({behavior: 'smooth'});
    }

    function downloadMarkdown() {
        const blob = new Blob([lastMarkdownReport], {type: 'text/markdown;charset=utf-8'});
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'final_cad_report.md';
        a.click();
    }

    (async () => {
        const stRes = await fetch('/status');
        const st = await stRes.json();
        document.getElementById('chat').innerHTML = `<div class="msg msg-system"><b>Initial Presentation:</b> ${esc(st.presentation)}</div>`;
        await loadNextQuestion();
    })();
</script>
</body>
</html>
"""


def _status_payload() -> Dict[str, Any]:
    beliefs_named = {
        CONDITIONS[k].name: round(v, 4)
        for k, v in CAD_ENGINE.beliefs.items()
    }
    return {
        "system": "Traceable Clinical CAD Engine (POMDP + KB RAG)",
        "version": "2.0.0",
        "case_id": CAD_ENGINE.case_id,
        "case_title": CAD_ENGINE.case_title,
        "presentation": CAD_ENGINE.patient_presentation,
        "budget_mode": CAD_ENGINE.budget_mode,
        "actions_taken": CAD_ENGINE.actions_taken,
        "questions_used": CAD_ENGINE.questions_used,
        "tests_used": CAD_ENGINE.tests_used,
        "max_actions": CAD_ENGINE.max_actions,
        "remaining_actions": CAD_ENGINE.remaining_actions,
        "concluded": CAD_ENGINE.concluded,
        "active_model": SESSION_CLIENT.model_name if SESSION_CLIENT.is_live else "No-Key Rule Fallback",
        "provider": SESSION_CLIENT.provider,
        "has_server_key": bool(SESSION_CLIENT.api_key),
        "last_llm_error": CAD_ENGINE.last_llm_error,
        "kb_chunks": len(SHARED_KB.chunks),
        "beliefs": beliefs_named,
        "observations": [o.model_dump() for o in CAD_ENGINE.observations.values()],
        "noise_artifacts": [n.model_dump() for n in CAD_ENGINE.noise_artifacts.values()],
        "cost": SESSION_TRACKER.summary(),
    }


class CADRequestHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, data: Any, content_type: str = "application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        if isinstance(data, str):
            self.wfile.write(data.encode("utf-8"))
        else:
            self.wfile.write(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    def do_OPTIONS(self):
        self._send(200, {})

    def do_GET(self):
        with ENGINE_LOCK:
            if self.path in ("/", "/ui"):
                self._send(200, HTML_DASHBOARD, content_type="text/html; charset=utf-8")
            elif self.path == "/status":
                self._send(200, _status_payload())
            elif self.path == "/question":
                if CAD_ENGINE.require_live_llm and not SESSION_CLIENT.is_live:
                    self._send(200, {
                        "requires_api_key": True,
                        "concluded": False,
                        "remaining_actions": CAD_ENGINE.remaining_actions,
                        "turn": None,
                    })
                    return
                try:
                    turn = CAD_ENGINE.get_next_action()
                except RuntimeError as e:
                    self._send(502, {"error": str(e), "concluded": False, "turn": None})
                    return
                self._send(200, {
                    "requires_api_key": False,
                    "concluded": CAD_ENGINE.concluded or turn is None,
                    "remaining_actions": CAD_ENGINE.remaining_actions,
                    "last_llm_error": CAD_ENGINE.last_llm_error,
                    "turn": turn.model_dump() if turn else None,
                })
            elif self.path == "/report":
                report = CAD_ENGINE.generate_final_report()
                cost = SESSION_TRACKER.summary()
                md = format_report_markdown(report, cost_summary=cost)
                self._send(200, {
                    "report": report.model_dump(),
                    "markdown": md,
                    "cost": cost,
                    "last_llm_error": CAD_ENGINE.last_llm_error,
                })
            else:
                self._send(404, {"error": "Endpoint not found"})

    def do_POST(self):
        global SESSION_CLIENT, CAD_ENGINE
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
            payload = json.loads(raw) if raw.strip() else {}
            if not isinstance(payload, dict):
                self._send(400, {"error": "JSON body must be an object"})
                return
        except Exception as e:
            self._send(400, {"error": f"Invalid JSON payload: {e}"})
            return

        with ENGINE_LOCK:
            if self.path in ("/configure", "/reset"):
                if payload.get("reset_cost"):
                    SESSION_TRACKER.reset()
                provider = str(payload.get("provider", SESSION_CLIENT.provider)).strip().lower()
                model_name = str(payload.get("model_name", SESSION_CLIENT.model_name)).strip()
                req_key = str(payload.get("api_key", "")).strip()
                # Preserve existing server/.env key unless user selected fallback explicitly
                api_key = "" if provider == "fallback" else (req_key or SESSION_CLIENT.api_key)
                if not api_key:
                    provider = "fallback"
                SESSION_CLIENT = LLMClient(
                    provider=provider,
                    model_name=model_name,
                    api_key=api_key,
                    tracker=SESSION_TRACKER,
                )
                case_id = payload.get("case_id", "CASE_1")
                if case_id not in CASE_PRESETS:
                    case_id = "CASE_1"
                budget_mode = payload.get("budget_mode", "ADAPTIVE_5")
                if budget_mode not in ("ADAPTIVE_5", "QUESTIONS_5", "QUESTION_AND_LABS"):
                    budget_mode = "ADAPTIVE_5"
                CAD_ENGINE = ClinicalWorldEngine(
                    case_id=case_id,
                    custom_presentation=payload.get("custom_presentation"),
                    budget_mode=budget_mode,
                    llm_client=SESSION_CLIENT,
                    kb_retriever=SHARED_KB,
                    require_live_llm=not bool(payload.get("allow_offline_test")),
                )
                self._send(200, _status_payload())

            elif self.path == "/reply":
                if CAD_ENGINE.require_live_llm and not SESSION_CLIENT.is_live:
                    self._send(400, {"error": "API key required: enter your OpenRouter or Anthropic API key first."})
                    return
                reply = str(payload.get("reply", "")).strip()
                if not reply:
                    self._send(400, {"error": "Missing 'reply' field"})
                    return
                try:
                    turn = CAD_ENGINE.submit_reply(reply, lab_values=payload.get("labs"))
                except ValueError as e:
                    self._send(400, {"error": str(e), "concluded": True})
                    return
                except RuntimeError as e:
                    self._send(502, {"error": str(e)})
                    return
                self._send(200, {
                    "turn": turn.model_dump(),
                    "concluded": CAD_ENGINE.concluded,
                    "remaining_actions": CAD_ENGINE.remaining_actions,
                    "last_llm_error": CAD_ENGINE.last_llm_error,
                    "status": _status_payload(),
                })

            elif self.path == "/lab":
                if CAD_ENGINE.require_live_llm and not SESSION_CLIENT.is_live:
                    self._send(400, {"error": "API key required: enter your OpenRouter or Anthropic API key first."})
                    return
                labs = payload.get("labs", {})
                notes = str(payload.get("notes", ""))
                if not isinstance(labs, dict):
                    self._send(400, {"error": "'labs' must be a JSON object"})
                    return
                try:
                    turn = CAD_ENGINE.submit_labs(labs, summary_note=notes)
                except ValueError as e:
                    self._send(400, {"error": str(e), "concluded": True})
                    return
                except RuntimeError as e:
                    self._send(502, {"error": str(e)})
                    return
                self._send(200, {
                    "turn": turn.model_dump(),
                    "concluded": CAD_ENGINE.concluded,
                    "remaining_actions": CAD_ENGINE.remaining_actions,
                    "filtered_noise": [n.model_dump() for n in CAD_ENGINE.noise_artifacts.values()],
                    "last_llm_error": CAD_ENGINE.last_llm_error,
                    "status": _status_payload(),
                })

            else:
                self._send(404, {"error": "Endpoint not found"})


def start_server(port: int = 8000):
    server = HTTPServer(("0.0.0.0", port), CADRequestHandler)
    print(f"[*] Traceable CAD Web UI & API running at http://localhost:{port}/")
    server.serve_forever()


if __name__ == "__main__":
    start_server()
