"""
Unified LLM Client Adapter for Traceable Clinical CAD Engine.
First-class support for:
- OpenRouter (anthropic/claude-3.5-haiku [Default], google/gemma-4-31b-it, google/gemma-2-27b-it)
- Direct Anthropic API (claude-3-5-haiku-20241022)
- Offline Deterministic Mode (zero API key required)
Enforces a strict $3.00 USD spending cap with token and USD tracking.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


class CostTracker:
    """Tracks token and USD spending against a hard $3.00 cutoff."""

    MAX_BUDGET_USD = 3.00

    def __init__(self, max_budget_usd: float = 3.00):
        self.MAX_BUDGET_USD = max_budget_usd
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_cost_usd: float = 0.0
        self.call_count: int = 0

    def reset(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.call_count = 0

    def estimate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        m = model.lower()
        if "haiku" in m:
            return (prompt_tokens * 0.80 / 1_000_000) + (completion_tokens * 4.00 / 1_000_000)
        if "gemma" in m:
            return (prompt_tokens * 0.20 / 1_000_000) + (completion_tokens * 0.40 / 1_000_000)
        return (prompt_tokens * 0.80 / 1_000_000) + (completion_tokens * 4.00 / 1_000_000)

    def record_usage(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        reported_cost_usd: Optional[float] = None,
    ) -> float:
        cost = (
            float(reported_cost_usd)
            if reported_cost_usd is not None
            else self.estimate_cost(model, prompt_tokens, completion_tokens)
        )
        self.total_input_tokens += int(prompt_tokens)
        self.total_output_tokens += int(completion_tokens)
        self.total_cost_usd += cost
        self.call_count += 1
        return cost

    def budget_exhausted(self) -> bool:
        return self.total_cost_usd >= self.MAX_BUDGET_USD

    def summary(self) -> Dict[str, Any]:
        return {
            "call_count": self.call_count,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "budget_limit_usd": self.MAX_BUDGET_USD,
            "remaining_budget_usd": round(max(0.0, self.MAX_BUDGET_USD - self.total_cost_usd), 6),
            "budget_exhausted": self.budget_exhausted(),
        }


COST_TRACKER = CostTracker()


class LLMClient:
    """Adapter supporting OpenRouter (Haiku/Gemma), Direct Anthropic, and Offline Fallback."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        tracker: Optional[CostTracker] = None,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "fallback")).strip().lower()
        self.api_key = (api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()

        # Auto-promote to openrouter if an OpenRouter key is supplied without explicit provider
        if self.provider == "fallback" and self.api_key.startswith("sk-or-"):
            self.provider = "openrouter"

        default_model = "anthropic/claude-3.5-haiku"
        if self.provider == "anthropic":
            default_model = "claude-3-5-haiku-20241022"
        elif self.provider == "gemma":
            default_model = "google/gemma-4-31b-it"

        self.model_name = (model_name or os.getenv("LLM_MODEL") or default_model).strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or OPENROUTER_URL).strip()
        self.tracker = tracker or COST_TRACKER
        self.last_error: Optional[str] = None

    @property
    def is_live(self) -> bool:
        return self.provider in {"openrouter", "gemma", "groq", "openai", "anthropic"} and bool(self.api_key)

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 1200,
        temperature: float = 0.15,
    ) -> Optional[str]:
        """Returns model text, or None if offline/budget exhausted."""
        self.last_error = None
        if not self.is_live or self.tracker.budget_exhausted():
            return None

        try:
            if self.provider == "anthropic":
                return self._call_anthropic(system_prompt, messages, max_tokens=max_tokens, temperature=temperature)
            return self._call_openrouter_compatible(system_prompt, messages, max_tokens=max_tokens, temperature=temperature)
        except Exception as e:
            self.last_error = str(e)
            raise

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 900,
    ) -> Optional[Dict[str, Any]]:
        """Calls live LLM and extracts JSON object safely; returns None on offline or parse failure."""
        raw = self.chat(system_prompt, [{"role": "user", "content": user_prompt}], max_tokens=max_tokens, temperature=0.1)
        if not raw:
            return None
        parsed = self._extract_json(raw)
        if parsed is None:
            self.last_error = "LLM returned non-JSON or truncated JSON response."
        return parsed

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        cleaned = text.strip()
        # 1. Direct parse
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        # 2. Fenced code block (greedy match handles nested braces cleanly)
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fence:
            try:
                obj = json.loads(fence.group(1))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

        # 3. Outermost braces slice
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        return None

    def _call_anthropic(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "User-Agent": "TraceableCAD/2.0",
        }
        model = self.model_name if "haiku" in self.model_name.lower() else "claude-3-5-haiku-20241022"
        # Strip provider prefix if someone passed anthropic/claude-...
        if "/" in model:
            model = model.split("/", 1)[1]

        cleaned: List[Dict[str, str]] = []
        for m in messages:
            role = m.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            content = m.get("content", "")
            if cleaned and cleaned[-1]["role"] == role:
                cleaned[-1]["content"] += "\n\n" + content
            else:
                cleaned.append({"role": role, "content": content})

        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": cleaned,
        }
        req = urllib.request.Request(
            ANTHROPIC_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        data = self._urlopen_with_retry(req, provider_label="Anthropic")

        usage = data.get("usage") or {}
        self.tracker.record_usage(
            model=model,
            prompt_tokens=usage.get("input_tokens") or 0,
            completion_tokens=usage.get("output_tokens") or 0,
        )
        content_blocks = data.get("content") or []
        if not content_blocks or not content_blocks[0].get("text"):
            raise RuntimeError("Anthropic API returned empty content.")
        return content_blocks[0]["text"]

    def _call_openrouter_compatible(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Traceable Clinical CAD Engine",
            "User-Agent": "TraceableCAD/2.0",
        }
        cleaned_history = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        # Gemma endpoints on OpenRouter/Google AI Studio often reject the "system" role;
        # fold system instructions cleanly into the first user message for Gemma models.
        if "gemma" in self.model_name.lower() and system_prompt.strip():
            if cleaned_history and cleaned_history[0]["role"] == "user":
                cleaned_history[0] = {
                    "role": "user",
                    "content": f"[CLINICAL SYSTEM INSTRUCTIONS]\n{system_prompt}\n\n[TASK]\n{cleaned_history[0]['content']}",
                }
            else:
                cleaned_history.insert(0, {"role": "user", "content": system_prompt})
            all_messages = cleaned_history
        else:
            all_messages = [{"role": "system", "content": system_prompt}] + cleaned_history
        payload = {
            "model": self.model_name,
            "messages": all_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        data = self._urlopen_with_retry(req, provider_label="OpenRouter/LLM")

        usage = data.get("usage") or {}
        self.tracker.record_usage(
            model=self.model_name,
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            reported_cost_usd=usage.get("cost"),
        )
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenRouter/LLM API returned no choices.")
        content = (choices[0].get("message") or {}).get("content")
        if not content:
            raise RuntimeError("OpenRouter/LLM API returned empty message content.")
        return content

    @staticmethod
    def _urlopen_with_retry(req: urllib.request.Request, provider_label: str) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                if e.code in (429, 500, 502, 503, 504) and attempt == 0:
                    last_exc = RuntimeError(f"{provider_label} API Error ({e.code}): {err_body}")
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"{provider_label} API Error ({e.code}): {err_body}")
            except (urllib.error.URLError, TimeoutError) as e:
                last_exc = RuntimeError(f"{provider_label} Network/Timeout Error: {e}")
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise last_exc
        raise last_exc or RuntimeError(f"{provider_label} request failed.")
