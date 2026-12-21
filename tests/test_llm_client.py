"""Unit tests for UnifiedLLMClient / GeminiClient across OpenAI Responses, Gemini v1 Interactions, and Chat Completions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from psc_agent.config import LLMConfig, load_config
from psc_agent.llm.client import (
    GeminiClient,
    LLMCallError,
    extract_interaction_output_text,
    extract_openai_responses_output_text,
    resolve_api_key,
)


def _mock_http_response(
    status_code: int = 200,
    payload: dict[str, Any] | None = None,
    text: str = "",
    headers: dict[str, str] | None = None,
    sse_lines: list[str] | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text or ("" if payload is None else str(payload))
    resp.headers = headers if headers is not None else {"content-type": "application/json"}
    resp.json.return_value = payload if payload is not None else {}
    resp.raise_for_status = MagicMock()
    if sse_lines is not None:
        resp.iter_lines.return_value = iter(sse_lines)
    return resp


def _gemini_4_neon_cfg(**kwargs: Any) -> LLMConfig:
    defaults: dict[str, Any] = {
        "display_name": "Gemini 4 Neon",
        "provider": "gemini_native",
        "model": "gemini-4-neon",
        "base_url": "https://generativelanguage.googleapis.com/v1",
        "api_key_env": "GEMINI_API_KEY",
        "thinking_level": "high",
        "price_input_per_1m_usd": 3.0,
        "price_cached_input_per_1m_usd": 0.15,
        "price_output_per_1m_usd": 15.0,
        "price_reasoning_per_1m_usd": 15.0,
    }
    defaults.update(kwargs)
    return LLMConfig(**defaults)


def test_default_config_matches_openai_responses() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.llm.provider == "openai_responses"
    assert cfg.llm.model == "gpt-6-sol"
    assert cfg.llm.base_url == "https://api.openai.com/v1"
    assert cfg.llm.api_key_env == "OPENAI_API_KEY"
    assert cfg.llm.api_key_toml_fallback is None
    assert cfg.llm.use_env_proxy is True
    assert cfg.llm.reasoning_effort == "high"
    assert cfg.llm.store_interactions is False
    assert cfg.llm.strict_model_identity is True
    assert cfg.llm.max_output_tokens == 65536
    assert cfg.llm.temperature is None
    assert cfg.llm.top_p is None


def test_resolve_api_key_env_priority_and_toml_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    toml_file = tmp_path / "config.toml"
    toml_file.write_text(
        'model_provider = "custom"\n'
        "[model_providers.custom]\n"
        'base_url = "https://relay.example.com/v1"\n'
        'experimental_bearer_token = "sk-from-toml-123456"\n',
        encoding="utf-8",
    )
    cfg = LLMConfig(api_key_env="TEST_OPENAI_KEY", api_key_toml_fallback=str(toml_file))

    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    key, src = resolve_api_key(cfg)
    assert key == "sk-from-toml-123456"
    assert src.startswith("toml:")

    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-from-env-999999")
    key2, src2 = resolve_api_key(cfg)
    assert key2 == "sk-from-env-999999"
    assert src2 == "env:TEST_OPENAI_KEY"


def test_openai_responses_unary_payload_usage_and_strict_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-relay")
    cfg = LLMConfig(
        provider="openai_responses",
        model="gpt-6-sol",
        base_url="https://api.example.com/v1",
        reasoning_effort="max",
        use_env_proxy=False,
        strict_model_identity=True,
        price_input_per_1m_usd=2.0,
        price_cached_input_per_1m_usd=0.2,
        price_output_per_1m_usd=10.0,
        price_reasoning_per_1m_usd=10.0,
    )
    client = GeminiClient(cfg)
    assert client._session.trust_env is False

    captured: dict[str, Any] = {}

    def fake_post(
        url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float, stream: bool
    ) -> MagicMock:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["stream"] = stream
        return _mock_http_response(
            200,
            {
                "id": "resp_123",
                "model": "gpt-6-sol",
                "status": "completed",
                "reasoning": {"effort": "max"},
                "output": [
                    {"type": "reasoning", "id": "rs_1"},
                    {
                        "type": "message",
                        "id": "msg_1",
                        "content": [{"type": "output_text", "text": '{"solver": "pisoFoam"}'}],
                    },
                ],
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 200},
                    "output_tokens": 500,
                    "output_tokens_details": {"reasoning_tokens": 400},
                    "total_tokens": 1500,
                },
            },
        )

    monkeypatch.setattr(client._session, "post", fake_post)
    res = client.generate_json(
        run_id="r1",
        case_id="Cavity/1",
        phase="planning",
        system_prompt="Return JSON only.",
        user_prompt="Simulate cavity flow.",
        expect_json=True,
    )

    assert captured["url"] == "https://api.example.com/v1/responses"
    assert captured["headers"]["Authorization"] == "Bearer sk-test-relay"
    assert captured["stream"] is False
    body = captured["json"]
    assert body["model"] == "gpt-6-sol"
    assert body["instructions"] == "Return JSON only."
    assert body["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Simulate cavity flow.\n\nReturn a valid JSON object."}],
        }
    ]
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "max"}
    assert body["text"] == {"format": {"type": "json_object"}}
    assert body["max_output_tokens"] == 65536
    assert "temperature" not in body
    assert "top_p" not in body

    assert res.parsed_json == {"solver": "pisoFoam"}
    assert res.interaction_id == "resp_123"
    assert res.tokens_in == 1000
    assert res.tokens_cached == 200
    assert res.tokens_out == 500
    assert res.tokens_reasoning == 400
    # output_tokens (500) already includes reasoning_tokens (400) because 1000 + 500 == 1500
    expected_cost = (800 * 2.0 + 200 * 0.2 + 500 * 10.0) / 1_000_000.0
    assert math.isclose(res.cost_usd, expected_cost, rel_tol=1e-9)
    assert res.record.thinking_level == "max"

    # Strict model identity blocks silent substitution without retrying
    monkeypatch.setattr(
        client._session,
        "post",
        lambda *a, **kw: _mock_http_response(
            200,
            {
                "id": "resp_bad",
                "model": "other-smaller-model",
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": '{"ok": 1}'}]}],
            },
        ),
    )
    with pytest.raises(LLMCallError, match="silent model substitution"):
        client.generate_json(run_id="r1", case_id="c", phase="p", system_prompt="s", user_prompt="u")


def test_openai_responses_sse_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-sse")
    cfg = LLMConfig(
        provider="openai_responses",
        model="gpt-6-sol",
        stream_responses=True,
        reasoning_effort="high",
    )
    client = GeminiClient(cfg)

    sse = [
        'data: {"type": "response.output_text.delta", "delta": "{\\"ok\\": "}'.encode("utf-8"),
        'data: {"type": "response.output_text.delta", "delta": "true, \\"unit\\": \\"m²/s\\", \\"span\\": \\"20 × 20 k–ε 0.01 Pa·s 1 g/cm³ 27 °C\\"}"}'.encode("utf-8"),
        (
            'data: {"type": "response.completed", "response": {"id": "resp_sse", "model": "gpt-6-sol", "status": "completed", '
            '"output": [{"type": "message", "content": [{"type": "output_text", "text": "{\\"ok\\": true, \\"unit\\": \\"m²/s\\", \\"span\\": \\"20 × 20 k–ε 0.01 Pa·s 1 g/cm³ 27 °C\\"}"}]}], '
            '"usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}}}'
        ).encode("utf-8"),
        b"data: [DONE]",
    ]
    monkeypatch.setattr(
        client._session,
        "post",
        # Omit charset=utf-8 intentionally to guard against requests ISO-8859-1 mojibake!
        lambda *a, **kw: _mock_http_response(
            200, headers={"content-type": "text/event-stream"}, sse_lines=sse
        ),
    )
    res = client.generate_json(run_id="r", case_id="c", phase="p", system_prompt="s", user_prompt="u")
    assert res.parsed_json == {
        "ok": True,
        "unit": "m²/s",
        "span": "20 × 20 k–ε 0.01 Pa·s 1 g/cm³ 27 °C",
    }
    assert res.interaction_id == "resp_sse"
    assert res.tokens_in == 12
    assert res.tokens_out == 8


def test_extract_openai_responses_output_text_fallback() -> None:
    assert extract_openai_responses_output_text({"output_text": '{"x": 1}'}) == '{"x": 1}'


def test_minimal_thinking_level_rejected_for_gemini_4() -> None:
    with pytest.raises(ValidationError):
        _gemini_4_neon_cfg(thinking_level="minimal")


def test_extract_interaction_output_text_trailing_model_output() -> None:
    steps = [
        {"type": "user_input", "content": [{"type": "text", "text": "ignore me"}]},
        {"type": "thought", "signature": "sig1", "summary": [{"type": "text", "text": "internal thought"}]},
        {"type": "model_output", "content": [{"type": "text", "text": "earlier draft"}]},
        {"type": "thought", "signature": "sig2", "summary": [{"type": "text", "text": "second thought"}]},
        {
            "type": "model_output",
            "content": [
                {"type": "text", "text": '{"a": '},
                {"type": "text", "text": "1"},
            ],
        },
        {"type": "model_output", "content": [{"type": "text", "text": "}"}]},
    ]
    assert extract_interaction_output_text(steps) == '{"a": 1}'


def test_gemini_native_v1_interactions_payload_and_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")
    cfg = _gemini_4_neon_cfg(seed=42)
    client = GeminiClient(cfg)

    captured: dict[str, Any] = {}

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> MagicMock:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _mock_http_response(
            200,
            {
                "id": "int_abc123",
                "model": "gemini-4-neon",
                "status": "completed",
                "steps": [
                    {"type": "user_input", "content": [{"type": "text", "text": "hi"}]},
                    {"type": "thought", "signature": "sig_xyz", "summary": [{"type": "text", "text": "thinking"}]},
                    {"type": "model_output", "content": [{"type": "text", "text": '{"solver": "pisoFoam"}'}]},
                ],
                "usage": {
                    "total_input_tokens": 100_000,
                    "total_cached_tokens": 40_000,
                    "total_output_tokens": 2_000,
                    "total_thought_tokens": 8_000,
                    "total_tokens": 110_000,
                },
            },
        )

    monkeypatch.setattr(client._session, "post", fake_post)
    schema = {"type": "object", "properties": {"solver": {"type": "string"}}, "required": ["solver"]}
    res = client.generate_json(
        run_id="r1",
        case_id="Cavity/1",
        phase="planning",
        system_prompt="Return strict JSON.",
        user_prompt="Simulate cavity flow.",
        expect_json=True,
        json_schema=schema,
    )

    assert captured["url"] == "https://generativelanguage.googleapis.com/v1/interactions"
    assert captured["headers"]["x-goog-api-key"] == "test-secret-key"
    body = captured["json"]
    assert body["model"] == "gemini-4-neon"
    assert body["input"] == "Simulate cavity flow."
    assert body["system_instruction"] == "Return strict JSON."
    assert body["store"] is False
    assert body["generation_config"] == {
        "max_output_tokens": 65536,
        "thinking_level": "high",
        "seed": 42,
    }
    for forbidden in ("temperature", "top_p", "topP", "top_k", "thinkingConfig", "thinkingBudget", "thinking_budget"):
        assert forbidden not in body
        assert forbidden not in body["generation_config"]
    assert body["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": schema,
    }

    assert res.json_schema_valid is True
    assert res.parsed_json == {"solver": "pisoFoam"}
    assert res.interaction_id == "int_abc123"
    assert res.tokens_in == 100_000
    assert res.tokens_cached == 40_000
    assert res.tokens_out == 2_000
    assert res.tokens_reasoning == 8_000
    assert math.isclose(res.cost_usd, 0.336, rel_tol=1e-9)
    assert res.record.thinking_level == "high"
    assert res.record.temperature is None
    assert res.record.top_p is None


def test_cost_estimation_no_double_count_when_thoughts_included_in_output() -> None:
    client = GeminiClient(_gemini_4_neon_cfg())
    cost = client._estimate_cost(t_in=10_000, t_out=5_000, t_reas=3_000, t_cached=0, t_total=15_000)
    expected = (10_000 * 3.0 + 5_000 * 15.0) / 1_000_000.0
    assert math.isclose(cost, expected, rel_tol=1e-9)


def test_4xx_errors_do_not_retry_and_5xx_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    cfg = _gemini_4_neon_cfg(max_retries=2, retry_backoff_s=0.0)
    client = GeminiClient(cfg)

    calls = {"n": 0}

    def fail_403(*args: Any, **kwargs: Any) -> MagicMock:
        calls["n"] += 1
        return _mock_http_response(403, text="Paid tier required")

    monkeypatch.setattr(client._session, "post", fail_403)
    with pytest.raises(LLMCallError, match="after 1 attempt"):
        client.generate_json(
            run_id="r1", case_id="Cavity/1", phase="planning", system_prompt="s", user_prompt="u"
        )
    assert calls["n"] == 1

    calls["n"] = 0

    def transient_503(*args: Any, **kwargs: Any) -> MagicMock:
        calls["n"] += 1
        if calls["n"] == 1:
            return _mock_http_response(503, text="Service temporarily unavailable")
        return _mock_http_response(
            200,
            {
                "id": "int_retry_ok",
                "model": "gemini-4-neon",
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": '{"ok": true}'}]}],
                "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15},
            },
        )

    monkeypatch.setattr(client._session, "post", transient_503)
    res = client.generate_json(
        run_id="r1", case_id="Cavity/1", phase="planning", system_prompt="s", user_prompt="u"
    )
    assert calls["n"] == 2
    assert res.retry_count == 1
    assert res.parsed_json == {"ok": True}


def test_failed_and_empty_incomplete_interactions_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = GeminiClient(_gemini_4_neon_cfg(max_retries=0))

    monkeypatch.setattr(
        client._session,
        "post",
        lambda *a, **kw: _mock_http_response(
            200,
            {"id": "int_fail", "status": "failed", "errors": [{"message": "bad request"}], "steps": []},
        ),
    )
    with pytest.raises(LLMCallError, match="interaction failed"):
        client.generate_json(run_id="r", case_id="c", phase="p", system_prompt="s", user_prompt="u")

    monkeypatch.setattr(
        client._session,
        "post",
        lambda *a, **kw: _mock_http_response(
            200,
            {
                "id": "int_inc",
                "status": "incomplete",
                "steps": [{"type": "thought", "signature": "sig", "summary": []}],
            },
        ),
    )
    with pytest.raises(LLMCallError, match="raising max_output_tokens"):
        client.generate_json(run_id="r", case_id="c", phase="p", system_prompt="s", user_prompt="u")


def test_list_available_models_v1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = GeminiClient(_gemini_4_neon_cfg())
    seen: dict[str, Any] = {}

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> MagicMock:
        seen["url"] = url
        seen["headers"] = headers
        return _mock_http_response(
            200,
            {"models": [{"name": "models/gemini-4-neon"}, {"name": "models/gemini-4-hydrogen"}]},
        )

    monkeypatch.setattr(client._session, "get", fake_get)
    models = client.list_available_models()
    assert seen["url"] == "https://generativelanguage.googleapis.com/v1/models"
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    assert models == ["gemini-4-neon", "gemini-4-hydrogen"]


def test_openai_compatible_omits_unset_sampling_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "proxy-key")
    cfg = LLMConfig(provider="openai_compatible", base_url="https://proxy.example.com/v1")
    client = GeminiClient(cfg)
    captured: dict[str, Any] = {}

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> MagicMock:
        captured["url"] = url
        captured["json"] = json
        return _mock_http_response(
            200,
            {
                "id": "chatcmpl_1",
                "model": "gpt-6-sol",
                "choices": [{"message": {"content": '{"ok": 1}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    monkeypatch.setattr(client._session, "post", fake_post)
    res = client.generate_json(run_id="r", case_id="c", phase="p", system_prompt="s", user_prompt="u")
    assert captured["url"] == "https://proxy.example.com/v1/chat/completions"
    assert "temperature" not in captured["json"]
    assert "top_p" not in captured["json"]
    assert res.parsed_json == {"ok": 1}
