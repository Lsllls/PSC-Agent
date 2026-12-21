"""Zero-extra-dependency LLM client with JSON extraction, retries, and exact token accounting.

Supports four providers via `config.llm.provider`:
  1. `openai_responses`: OpenAI Responses API and compatible endpoints
     (`POST {base_url}/responses`, supports `reasoning.effort`, `store: false`,
     `text.format` structured JSON, and both unary JSON & SSE streaming).
  2. `openai_compatible`: OpenAI Chat Completions compatible gateways
     (`POST {base_url}/chat/completions`).
  3. `gemini_native`: Google Gemini Developer API — GA `v1` Interactions API
     (`POST {base_url}/interactions`, default `https://generativelanguage.googleapis.com/v1`,
     top-level polymorphic `response_format`, `thinking_level`, trailing `model_output` steps).
  4. `mock`: Deterministic offline responder strictly for unit/CI tests (always tagged `synthetic=True`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from psc_agent.config import LLMConfig
from psc_agent.logging_io.schemas import LLMCallRecord


class LLMCallError(RuntimeError):
    """Raised when an LLM request fails after all retries or returns unparseable output."""


class _NonRetryableLLMError(RuntimeError):
    """Internal error for fatal 4xx client/auth errors that should not be retried."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    parsed_json: dict[str, Any] | None
    model_id: str
    model_version: str
    provider: str
    synthetic: bool
    latency_ms: float
    tokens_in: int
    tokens_out: int
    tokens_reasoning: int
    cost_usd: float
    retry_count: int
    json_schema_valid: bool
    prompt_sha256: str
    response_sha256: str
    record: LLMCallRecord
    tokens_cached: int = 0
    interaction_id: str = ""


def resolve_api_key(config: LLMConfig) -> tuple[str, str]:
    """Resolve API key from env var first, then optional local TOML fallback.

    Returns `(api_key, source_label)` without ever embedding secrets in repository configs.
    """
    env_val = os.environ.get(config.api_key_env, "").strip()
    if env_val:
        return env_val, f"env:{config.api_key_env}"

    if config.api_key_toml_fallback:
        toml_path = Path(os.path.expanduser(config.api_key_toml_fallback))
        if toml_path.is_file():
            with toml_path.open("rb") as f:
                data = tomllib.load(f)
            prov_name = str(data.get("model_provider") or "custom")
            providers = data.get("model_providers") or {}
            prov = providers.get(prov_name) or {}
            for key_field in ("experimental_bearer_token", "api_key", "bearer_token"):
                tok = str(prov.get(key_field) or "").strip()
                if tok:
                    return tok, f"toml:{toml_path}#{prov_name}.{key_field}"
            env_key_name = str(prov.get("env_key") or "").strip()
            if env_key_name:
                tok = os.environ.get(env_key_name, "").strip()
                if tok:
                    return tok, f"env:{env_key_name}"
        auth_json = toml_path.parent / "auth.json"
        if auth_json.is_file():
            try:
                auth_data = json.loads(auth_json.read_text(encoding="utf-8"))
                tok = str(auth_data.get("OPENAI_API_KEY") or auth_data.get(config.api_key_env) or "").strip()
                if tok:
                    return tok, f"json:{auth_json}"
            except Exception:
                pass

    return "", "unset"


def extract_interaction_output_text(steps: list[dict[str, Any]]) -> str:
    """Return combined text from the trailing consecutive run of `model_output` steps.

    Matches the official `google-genai` `interaction.output_text` helper semantics while
    ignoring `user_input`, `thought`, and intermediate tool steps.
    """
    trailing_texts: list[str] = []
    seen_model_output = False
    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        if step.get("type") == "model_output":
            seen_model_output = True
            parts = [
                str(item.get("text") or "")
                for item in (step.get("content") or [])
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            trailing_texts.append("".join(parts))
        elif seen_model_output:
            break
    trailing_texts.reverse()
    return "".join(trailing_texts)


def extract_openai_responses_output_text(data: dict[str, Any]) -> str:
    """Extract concatenated assistant output text from an OpenAI Responses API object."""
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content") or []:
            if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                parts.append(str(block.get("text") or ""))
    joined = "".join(parts)
    if joined:
        return joined
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    return ""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON object from raw LLM output (handles fenced ```json blocks)."""
    s = raw_text.strip()
    if s.startswith("{") and s.endswith("}"):
        return json.loads(s)
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.S | re.I)
    if m:
        return json.loads(m.group(1))
    # Scan balanced braces from first '{'
    i0 = s.find("{")
    if i0 < 0:
        raise ValueError("No JSON object found in LLM response")
    depth = 0
    in_str = False
    esc = False
    for i in range(i0, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(s[i0 : i + 1])
    raise ValueError("Unterminated JSON object in LLM response")


class GeminiClient:
    """Unified LLM client across OpenAI Responses, OpenAI Chat Completions, and Gemini v1 Interactions APIs."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        on_start: Callable[[str], None] | None = None,
        on_end: Callable[[str], None] | None = None,
        mock_handler: Callable[[str, str, str], dict[str, Any] | str] | None = None,
    ) -> None:
        self.config = config
        self._on_start = on_start
        self._on_end = on_end
        self._mock_handler = mock_handler
        self._session = requests.Session()
        self._session.trust_env = bool(config.use_env_proxy)
        self._call_counter = 0

    def _api_key(self) -> str:
        if self.config.provider == "mock":
            return ""
        key, _ = resolve_api_key(self.config)
        if not key:
            hint = f" or configure `api_key_toml_fallback`" if not self.config.api_key_toml_fallback else f" (fallback {self.config.api_key_toml_fallback!r} also had no token)"
            raise LLMCallError(
                f"Missing API key environment variable {self.config.api_key_env!r}{hint}. "
                f"Set it before running real {self.config.display_name} experiments "
                f"(e.g. `$env:{self.config.api_key_env} = 'your-key'`)."
            )
        return key

    def _estimate_cost(
        self,
        t_in: int,
        t_out: int,
        t_reas: int,
        t_cached: int = 0,
        t_total: int = 0,
    ) -> float:
        cached = min(max(0, t_cached), max(0, t_in))
        uncached_in = max(0, t_in - cached)
        # Avoid double-counting thought/reasoning tokens when a provider includes them inside t_out
        # (e.g. OpenAI Responses API reports output_tokens inclusive of output_tokens_details.reasoning_tokens).
        if t_total > 0 and t_reas > 0 and (t_in + t_out) >= t_total:
            billable_reas = 0
        else:
            billable_reas = max(0, t_reas)
        return (
            uncached_in * self.config.price_input_per_1m_usd
            + cached * self.config.price_cached_input_per_1m_usd
            + max(0, t_out) * self.config.price_output_per_1m_usd
            + billable_reas * self.config.price_reasoning_per_1m_usd
        ) / 1_000_000.0

    def _check_model_identity(self, returned_model: str) -> None:
        if not self.config.strict_model_identity:
            return
        req = self.config.model.removeprefix("models/")
        got = returned_model.removeprefix("models/")
        if got != req and not got.startswith(req + "-"):
            raise _NonRetryableLLMError(
                f"Returned model identity {returned_model!r} differs from requested {self.config.model!r}; "
                "silent model substitution is blocked when strict_model_identity=true."
            )

    def list_available_models(self) -> list[str]:
        """Query the configured API endpoint for available model identifiers."""
        if self.config.provider == "mock":
            return [f"mock-{self.config.model}"]
        key = self._api_key()
        base = self.config.base_url.rstrip("/")
        if self.config.provider == "gemini_native":
            resp = self._session.get(
                f"{base}/models",
                headers={"x-goog-api-key": key},
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "").removeprefix("models/") for m in data.get("models", [])]
        resp = self._session.get(
            f"{base}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return [m.get("id", "") for m in data.get("data", [])]

    def generate_json(
        self,
        *,
        run_id: str,
        case_id: str,
        phase: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self._call_counter += 1
        call_idx = self._call_counter
        prompt_hash = hashlib.sha256(f"{system_prompt}\n---\n{user_prompt}".encode("utf-8")).hexdigest()

        if self._on_start:
            self._on_start("llm")
        t0 = time.perf_counter()
        retries = 0
        last_err = ""
        text = ""
        model_ver = self.config.model
        interaction_id = ""
        t_in = t_out = t_reas = t_cached = t_total = 0

        try:
            if self.config.provider == "mock":
                if self._mock_handler is None:
                    raise LLMCallError("Mock provider requires mock_handler")
                out = self._mock_handler(phase, system_prompt, user_prompt)
                text = json.dumps(out, ensure_ascii=False) if isinstance(out, dict) else str(out)
                model_ver = f"mock/{self.config.model}"
                t_in = max(1, len(user_prompt) // 4)
                t_out = max(1, len(text) // 4)
                t_total = t_in + t_out
            else:
                key = self._api_key()
                for attempt in range(self.config.max_retries + 1):
                    retries = attempt
                    try:
                        if self.config.provider == "openai_responses":
                            text, model_ver, t_in, t_out, t_reas, t_cached, t_total, interaction_id = (
                                self._call_openai_responses(
                                    key, system_prompt, user_prompt, expect_json, json_schema
                                )
                            )
                        elif self.config.provider == "gemini_native":
                            text, model_ver, t_in, t_out, t_reas, t_cached, t_total, interaction_id = (
                                self._call_gemini_interactions(
                                    key, system_prompt, user_prompt, expect_json, json_schema
                                )
                            )
                        elif self.config.provider == "openai_compatible":
                            text, model_ver, t_in, t_out, t_reas, t_cached, t_total, interaction_id = (
                                self._call_openai_compat(key, system_prompt, user_prompt, expect_json)
                            )
                        else:
                            raise _NonRetryableLLMError(f"Unsupported LLM provider: {self.config.provider!r}")
                        last_err = ""
                        break
                    except _NonRetryableLLMError as exc:
                        last_err = str(exc)
                        break
                    except Exception as exc:
                        last_err = str(exc)
                        if attempt < self.config.max_retries:
                            # Reset pooled keep-alive socket on transport drops (RemoteDisconnected / SSLEOFError / chunk drop).
                            if isinstance(exc, (requests.exceptions.RequestException, OSError)):
                                try:
                                    self._session.close()
                                except Exception:
                                    pass
                                self._session = requests.Session()
                                self._session.trust_env = bool(self.config.use_env_proxy)
                            time.sleep(min(30.0, self.config.retry_backoff_s * (2**attempt)))
                if last_err:
                    raise LLMCallError(
                        f"{self.config.display_name} API error after {retries + 1} attempt(s): {last_err}"
                    )
        finally:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if self._on_end:
                self._on_end("llm")

        parsed: dict[str, Any] | None = None
        schema_ok = True
        parse_err = ""
        if expect_json:
            try:
                parsed = extract_json_object(text)
            except Exception as exc:
                schema_ok = False
                parse_err = f"JSON parse error: {exc}"

        resp_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cost = self._estimate_cost(t_in, t_out, t_reas, t_cached=t_cached, t_total=t_total)
        effort_label = (
            self.config.thinking_level
            if self.config.provider == "gemini_native"
            else self.config.reasoning_effort
        )
        temp_logged = self.config.temperature if self.config.provider == "openai_compatible" else None
        top_p_logged = self.config.top_p if self.config.provider == "openai_compatible" else None

        rec = LLMCallRecord(
            run_id=run_id,
            case_id=case_id,
            call_idx=call_idx,
            phase=phase,
            model_id=self.config.model,
            model_version=model_ver,
            provider=self.config.provider,
            synthetic=(self.config.provider == "mock"),
            thinking_level=effort_label,
            temperature=temp_logged,
            top_p=top_p_logged,
            latency_ms=round(latency_ms, 2),
            tokens_in=t_in,
            tokens_cached=t_cached,
            tokens_out=t_out,
            tokens_reasoning=t_reas,
            cost_usd=round(cost, 6),
            interaction_id=interaction_id,
            json_schema_valid=schema_ok,
            retry_count=retries,
            prompt_sha256=prompt_hash,
            response_sha256=resp_hash,
            error=parse_err,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        return LLMResponse(
            text=text,
            parsed_json=parsed,
            model_id=self.config.model,
            model_version=model_ver,
            provider=self.config.provider,
            synthetic=(self.config.provider == "mock"),
            latency_ms=latency_ms,
            tokens_in=t_in,
            tokens_out=t_out,
            tokens_reasoning=t_reas,
            cost_usd=cost,
            retry_count=retries,
            json_schema_valid=schema_ok,
            prompt_sha256=prompt_hash,
            response_sha256=resp_hash,
            record=rec,
            tokens_cached=t_cached,
            interaction_id=interaction_id,
        )

    def _call_openai_responses(
        self,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
        json_schema: dict[str, Any] | None,
    ) -> tuple[str, str, int, int, int, int, int, str]:
        """Call OpenAI Responses API (`POST {base_url}/responses`), supporting unary JSON & SSE."""
        base = self.config.base_url.rstrip("/")
        url = f"{base}/responses"

        effective_input = user_prompt
        if expect_json and not (json_schema and self.config.strict_json_schema):
            # Strict OpenAI Responses endpoints require the word "json" in the input message (not only instructions).
            if "json" not in effective_input.lower():
                effective_input = f"{effective_input}\n\nReturn a valid JSON object."

        body: dict[str, Any] = {
            "model": self.config.model,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": effective_input}],
                }
            ],
            "store": bool(self.config.store_interactions),
            "max_output_tokens": int(self.config.max_output_tokens),
        }
        if system_prompt:
            body["instructions"] = system_prompt
        if self.config.reasoning_effort:
            body["reasoning"] = {"effort": self.config.reasoning_effort}
        if expect_json:
            if json_schema and self.config.strict_json_schema:
                body["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": "psc_response",
                        "schema": json_schema,
                        "strict": True,
                    }
                }
            else:
                body["text"] = {"format": {"type": "json_object"}}
        if self.config.stream_responses:
            body["stream"] = True

        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if self.config.stream_responses:
            headers["Accept"] = "text/event-stream"
            headers["Cache-Control"] = "no-cache"
            headers["Connection"] = "close"

        resp = self._session.post(
            url,
            headers=headers,
            json=body,
            timeout=self.config.timeout_s,
            stream=bool(self.config.stream_responses),
        )
        try:
            if resp.status_code in (400, 401, 403, 404):
                raise _NonRetryableLLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")

            content_type = str(resp.headers.get("content-type") or "").lower()
            streamed_deltas: list[str] = []
            if self.config.stream_responses and "text/event-stream" in content_type:
                # Per WHATWG SSE spec, event streams are ALWAYS UTF-8 even when `charset=utf-8`
                # is omitted from Content-Type (requests defaults text/* to ISO-8859-1 otherwise!).
                resp.encoding = "utf-8"
                data: dict[str, Any] = {}
                for raw_item in resp.iter_lines(decode_unicode=False):
                    if not raw_item:
                        continue
                    raw_line = (
                        raw_item.decode("utf-8", errors="replace")
                        if isinstance(raw_item, (bytes, bytearray))
                        else str(raw_item)
                    )
                    if not raw_line.startswith("data: "):
                        continue
                    payload = raw_line[6:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except Exception:
                        continue
                    ev_type = ev.get("type", "")
                    if ev_type == "response.output_text.delta":
                        streamed_deltas.append(str(ev.get("delta") or ""))
                    elif ev_type in ("response.completed", "response.failed", "response.incomplete"):
                        if isinstance(ev.get("response"), dict):
                            data = ev["response"]
                    elif ev_type == "error":
                        raise RuntimeError(f"OpenAI Responses SSE error: {json.dumps(ev)[:400]}")
            else:
                data = resp.json()
        finally:
            resp.close()

        resp_id = str(data.get("id") or "")
        status = str(data.get("status") or "")
        if status in ("failed", "cancelled"):
            err_obj = data.get("error") or {}
            msg = f"OpenAI response {status} (id={resp_id}): {json.dumps(err_obj, ensure_ascii=False)[:400]}"
            if isinstance(err_obj, dict) and err_obj.get("type") == "invalid_request_error":
                raise _NonRetryableLLMError(msg)
            raise RuntimeError(msg)

        model_ver = str(data.get("model") or self.config.model)
        self._check_model_identity(model_ver)

        text = extract_openai_responses_output_text(data) or "".join(streamed_deltas)
        if not text:
            hint = ""
            if status == "incomplete":
                hint = " (consider raising max_output_tokens or lowering reasoning_effort)"
            raise RuntimeError(
                f"No output_text in OpenAI response (id={resp_id}, status={status!r}){hint}: "
                f"{json.dumps(data)[:400]}"
            )

        usage = data.get("usage") or {}
        t_in = int(usage.get("input_tokens") or 0)
        in_details = usage.get("input_tokens_details") or {}
        t_cached = int(in_details.get("cached_tokens") or 0)
        t_out = int(usage.get("output_tokens") or 0)
        out_details = usage.get("output_tokens_details") or {}
        t_reas = int(out_details.get("reasoning_tokens") or 0)
        t_total = int(usage.get("total_tokens") or 0)
        return text, model_ver, t_in, t_out, t_reas, t_cached, t_total, resp_id

    def _call_gemini_interactions(
        self,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
        json_schema: dict[str, Any] | None,
    ) -> tuple[str, str, int, int, int, int, int, str]:
        """Call the official GA Gemini Interactions API (`POST /v1/interactions`)."""
        base = self.config.base_url.rstrip("/")
        model = self.config.model.removeprefix("models/")
        url = f"{base}/interactions"

        gen_cfg: dict[str, Any] = {
            "max_output_tokens": int(self.config.max_output_tokens),
        }
        if self.config.thinking_level:
            gen_cfg["thinking_level"] = self.config.thinking_level
        if self.config.seed is not None:
            gen_cfg["seed"] = int(self.config.seed)

        body: dict[str, Any] = {
            "model": model,
            "input": user_prompt,
            "store": bool(self.config.store_interactions),
            "generation_config": gen_cfg,
        }
        if system_prompt:
            body["system_instruction"] = system_prompt
        if expect_json:
            resp_fmt: dict[str, Any] = {
                "type": "text",
                "mime_type": "application/json",
            }
            if json_schema and self.config.strict_json_schema:
                resp_fmt["schema"] = json_schema
            body["response_format"] = resp_fmt

        resp = self._session.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
            timeout=self.config.timeout_s,
        )
        if resp.status_code in (400, 401, 403, 404):
            raise _NonRetryableLLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        interaction_id = str(data.get("id") or "")
        status = str(data.get("status") or "")
        if status in ("failed", "cancelled"):
            errs = data.get("errors") or []
            raise RuntimeError(
                f"Gemini interaction {status} (id={interaction_id}): {json.dumps(errs)[:400]}"
            )

        model_ver = str(data.get("model") or self.config.model)
        self._check_model_identity(model_ver)

        steps = data.get("steps") or []
        text = extract_interaction_output_text(steps)
        if not text:
            hint = ""
            if status == "incomplete":
                hint = " (consider raising max_output_tokens or lowering thinking_level)"
            raise RuntimeError(
                f"No model_output text in Gemini interaction (id={interaction_id}, status={status!r}){hint}: "
                f"{json.dumps(data)[:400]}"
            )

        usage = data.get("usage") or {}
        t_in = int(usage.get("total_input_tokens") or 0)
        t_cached = int(usage.get("total_cached_tokens") or 0)
        t_out = int(usage.get("total_output_tokens") or 0)
        t_reas = int(usage.get("total_thought_tokens") or 0)
        t_total = int(usage.get("total_tokens") or 0)
        return text, model_ver, t_in, t_out, t_reas, t_cached, t_total, interaction_id

    def _call_openai_compat(
        self,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool,
    ) -> tuple[str, str, int, int, int, int, int, str]:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/chat/completions"
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            body["top_p"] = self.config.top_p
        if expect_json:
            body["response_format"] = {"type": "json_object"}
        if self.config.reasoning_effort:
            body["reasoning_effort"] = self.config.reasoning_effort
        if self.config.seed is not None:
            body["seed"] = int(self.config.seed)

        resp = self._session.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=self.config.timeout_s,
        )
        if resp.status_code in (400, 401, 403, 404):
            raise _NonRetryableLLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices: {json.dumps(data)[:400]}")
        model_ver = str(data.get("model") or self.config.model)
        self._check_model_identity(model_ver)

        text = str((choices[0].get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        t_in = int(usage.get("prompt_tokens") or 0)
        p_details = usage.get("prompt_tokens_details") or {}
        t_cached = int(p_details.get("cached_tokens") or 0)
        t_out = int(usage.get("completion_tokens") or 0)
        c_details = usage.get("completion_tokens_details") or {}
        t_reas = int(c_details.get("reasoning_tokens") or 0)
        t_total = int(usage.get("total_tokens") or 0)
        req_id = str(data.get("id") or "")
        return text, model_ver, t_in, t_out, t_reas, t_cached, t_total, req_id


# Alias for readability when using OpenAI Responses / multi-provider backends.
UnifiedLLMClient = GeminiClient
