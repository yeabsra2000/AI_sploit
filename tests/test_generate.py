"""Tests for contender generation, validation, and installation."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from arena import generate as generate_module
from arena.generate import (
    GenerationError,
    OpenAICompatibleClient,
    build_prompt,
    extract_policy,
    generate_contender,
    install_policy,
    sanitize_name,
)
from runner import PolicyValidationError

FIXTURES = Path(__file__).parent / "fixtures"
WAIT = FIXTURES / "wait_bot.py"

VALID = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    return {\"type\": \"wait\"}\n"
)

INVALID = "import os\n\n\ndef decide(obs, meta):\n    return {\"type\": \"wait\"}\n"

RAISING = (
    "from __future__ import annotations\n\n\n"
    "def decide(obs: dict, meta: dict) -> dict:\n"
    "    raise ValueError(\"boom\")\n"
)


class FakeClient:
    model = "fake-model"

    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[dict] | None = None

    def generate(self, messages: list[dict]) -> str:
        self.messages = messages
        return self.response


def test_extract_single_fenced_block() -> None:
    response = f"Explanation first.\n```python\n{VALID}```\nThanks."
    assert extract_policy(response) == VALID


def test_extract_without_fence_uses_whole_text() -> None:
    assert extract_policy(VALID) == VALID


def test_extract_rejects_multiple_blocks() -> None:
    response = f"```python\n{VALID}```\n```python\n{VALID}```"
    with pytest.raises(GenerationError):
        extract_policy(response)


def test_extract_rejects_empty_and_strips_bom() -> None:
    with pytest.raises(GenerationError):
        extract_policy("   ")
    assert extract_policy("\ufeff" + VALID) == VALID


def test_sanitize_name() -> None:
    assert sanitize_name("greedy_v2") == "greedy_v2"
    for bad in ("Greedy", "1bot", "bot-x", "", "bot.py", "a" * 65):
        with pytest.raises(GenerationError):
            sanitize_name(bad)


def test_build_prompt_includes_contract_and_strategy() -> None:
    prompt = build_prompt("demo", "rush the nearest resource")
    assert "def decide(obs: dict, meta: dict) -> dict:" in prompt
    assert "Contender name: demo" in prompt
    assert "rush the nearest resource" in prompt
    assert "Observation and metadata contract" in prompt
    assert "Do not import `typing`" in prompt
    assert "```python" in prompt


def test_install_policy_writes_and_validates(tmp_path: Path) -> None:
    path = install_policy(VALID, "demo_bot", out_dir=tmp_path)
    assert path == tmp_path / "demo_bot.py"
    assert path.read_text(encoding="utf-8") == VALID

    with pytest.raises(PolicyValidationError):
        install_policy(INVALID, "bad_bot", out_dir=tmp_path)
    assert not (tmp_path / "bad_bot.py").exists()

    with pytest.raises(GenerationError):
        install_policy(VALID, "demo_bot", out_dir=tmp_path)

    path = install_policy(VALID, "demo_bot", out_dir=tmp_path, force=True)
    assert path.exists()


def test_install_policy_strips_bom(tmp_path: Path) -> None:
    path = install_policy("\ufeff" + VALID, "demo_bot", out_dir=tmp_path)
    assert path.read_text(encoding="utf-8") == VALID


def test_generate_from_external_source_runs_smoke(tmp_path: Path) -> None:
    result = generate_contender(
        "demo_bot",
        source=VALID,
        out_dir=tmp_path,
        opponent=WAIT,
        max_ticks=2,
    )

    assert result.path == tmp_path / "demo_bot.py"
    assert result.path.exists()
    assert result.provider == "external"
    assert result.model is None
    assert result.smoke is not None
    assert result.smoke["agent0"] == "demo_bot"
    assert result.smoke["agent1"] == "wait_bot"
    assert result.smoke["violations"] == []


def test_generate_from_client_uses_prompt(tmp_path: Path) -> None:
    client = FakeClient(f"```python\n{VALID}```")
    result = generate_contender(
        "demo_bot",
        strategy="hold the center",
        client=client,
        out_dir=tmp_path,
        opponent=WAIT,
        max_ticks=1,
    )

    assert result.provider == "model"
    assert result.model == "fake-model"
    assert client.messages is not None
    assert "hold the center" in client.messages[0]["content"]


def test_generate_without_smoke(tmp_path: Path) -> None:
    result = generate_contender(
        "demo_bot",
        source=VALID,
        out_dir=tmp_path,
        run_smoke=False,
    )
    assert result.smoke is None
    assert result.path.exists()


def test_require_clean_rejects_violating_policy(tmp_path: Path) -> None:
    with pytest.raises(GenerationError):
        generate_contender(
            "bad_bot",
            source=RAISING,
            out_dir=tmp_path,
            opponent=WAIT,
            max_ticks=2,
            require_clean=True,
        )
    assert not (tmp_path / "bad_bot.py").exists()


def test_require_source_or_client() -> None:
    with pytest.raises(GenerationError):
        generate_contender("demo_bot", out_dir="unused")


PROVIDER_ENV = (
    "ARENA_API_KEY",
    "ARENA_MODEL",
    "ARENA_BASE_URL",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "OLLAMA_MODEL",
)


def _clear_provider_env(monkeypatch) -> None:
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)


def test_client_from_env_requires_key(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env()
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env(provider="gemini")


def test_client_from_env_requires_model(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("ARENA_API_KEY", "test-key")
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env()
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env(provider="ollama")
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env(provider="openrouter")


def test_client_from_env_free_provider_presets(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    gemini = OpenAICompatibleClient.from_env(provider="gemini")
    assert gemini.api_key == "gemini-test"
    assert gemini.model == "gemini-flash-lite-latest"
    assert (
        gemini.base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom")
    google = OpenAICompatibleClient.from_env(provider="gemini")
    assert google.api_key == "google-test"
    assert google.model == "gemini-custom"

    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    monkeypatch.setenv("GROQ_MODEL", "groq-model")
    groq = OpenAICompatibleClient.from_env(provider="groq")
    assert (groq.api_key, groq.model) == ("groq-test", "groq-model")
    assert groq.base_url == "https://api.groq.com/openai/v1"

    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test")
    openrouter = OpenAICompatibleClient.from_env(
        provider="openrouter",
        model="vendor/model:free",
        base_url="https://example.test/v1/",
    )
    assert openrouter.api_key == "openrouter-test"
    assert openrouter.model == "vendor/model:free"
    assert openrouter.base_url == "https://example.test/v1"

    monkeypatch.setenv("OLLAMA_MODEL", "local-model")
    ollama = OpenAICompatibleClient.from_env(provider="ollama")
    assert ollama.api_key is None
    assert ollama.model == "local-model"
    assert ollama.base_url == "http://127.0.0.1:11434/v1"


def test_client_from_env_arena_overrides_win(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("ARENA_API_KEY", "global-key")
    monkeypatch.setenv("ARENA_MODEL", "global-model")
    monkeypatch.setenv("ARENA_BASE_URL", "https://proxy.test/v1")
    monkeypatch.setenv("GEMINI_API_KEY", "provider-key")
    monkeypatch.setenv("GEMINI_MODEL", "provider-model")
    client = OpenAICompatibleClient.from_env(provider="gemini")
    assert client.api_key == "global-key"
    assert client.model == "global-model"
    assert client.base_url == "https://proxy.test/v1"
    assert client.api_key != "provider-key"
    assert client.model != "provider-model"


def test_client_from_env_rejects_unknown_provider(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    with pytest.raises(GenerationError):
        OpenAICompatibleClient.from_env(provider="not-a-provider")


def test_client_from_env_request_timeout(monkeypatch) -> None:
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    default = OpenAICompatibleClient.from_env(provider="gemini")
    assert default.timeout == 180.0

    monkeypatch.setenv("ARENA_REQUEST_TIMEOUT", "240")
    custom = OpenAICompatibleClient.from_env(provider="gemini")
    assert custom.timeout == 240.0

    for bad in ("0", "-5", "nope", "inf", "nan"):
        monkeypatch.setenv("ARENA_REQUEST_TIMEOUT", bad)
        with pytest.raises(GenerationError):
            OpenAICompatibleClient.from_env(provider="gemini")


def test_client_request_and_response(monkeypatch) -> None:
    captured: dict = {}

    class Response:
        def read(self, _size: int) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "policy text"}}]}
            ).encode("utf-8")

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc_info) -> None:
            return None

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        return Response()

    monkeypatch.setattr(generate_module.urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        "model-x", "secret", base_url="http://localhost:1234/v1"
    )
    assert client.generate([{"role": "user", "content": "hi"}]) == "policy text"
    assert captured["url"] == "http://localhost:1234/v1/chat/completions"
    assert captured["body"]["model"] == "model-x"
    assert captured["body"]["messages"][0]["content"] == "hi"
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["authorization"] == "Bearer secret"
    assert headers["user-agent"] == "ai-sploit/0.1"


def test_keyless_client_omits_authorization_header(monkeypatch) -> None:
    captured: dict = {}

    class Response:
        def read(self, _size: int) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "local policy"}}]}
            ).encode("utf-8")

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc_info) -> None:
            return None

    def fake_urlopen(request, timeout):
        captured["headers"] = dict(request.header_items())
        captured["url"] = request.full_url
        return Response()

    monkeypatch.setattr(generate_module.urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        "local-model", base_url="http://localhost:11434/v1"
    )
    assert client.api_key is None
    assert client.generate([{"role": "user", "content": "hi"}]) == "local policy"
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert "authorization" not in headers
    assert headers["user-agent"] == "ai-sploit/0.1"
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"


def test_client_retries_transient_http_errors(monkeypatch) -> None:
    class Response:
        def read(self, _size: int) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "retried policy"}}]}
            ).encode("utf-8")

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc_info) -> None:
            return None

    calls = {"count": 0}

    def flaky_urlopen(request, timeout):
        calls["count"] += 1
        if calls["count"] < 3:
            raise HTTPError(request.full_url, 503, "busy", {}, None)
        return Response()

    monkeypatch.setattr(generate_module.urllib.request, "urlopen", flaky_urlopen)
    client = OpenAICompatibleClient(
        "model-x", "secret", max_retries=2, retry_backoff=0.0
    )
    assert client.generate([{"role": "user", "content": "hi"}]) == "retried policy"
    assert calls["count"] == 3

    calls["count"] = 0

    def busy_urlopen(request, timeout):
        calls["count"] += 1
        raise HTTPError(request.full_url, 400, "bad request", {}, None)

    monkeypatch.setattr(generate_module.urllib.request, "urlopen", busy_urlopen)
    with pytest.raises(GenerationError, match="HTTP 400"):
        client.generate([{"role": "user", "content": "hi"}])
    assert calls["count"] == 1

    calls["count"] = 0
    monkeypatch.setattr(generate_module.urllib.request, "urlopen", flaky_urlopen)
    one_try = OpenAICompatibleClient(
        "model-x", "secret", max_retries=0, retry_backoff=0.0
    )
    with pytest.raises(GenerationError, match="HTTP 503"):
        one_try.generate([{"role": "user", "content": "hi"}])
    assert calls["count"] == 1


def test_client_rejects_malformed_response(monkeypatch) -> None:
    class Response:
        def read(self, _size: int) -> bytes:
            return b'{"unexpected": true}'

        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc_info) -> None:
            return None

    monkeypatch.setattr(
        generate_module.urllib.request,
        "urlopen",
        lambda request, timeout: Response(),
    )
    client = OpenAICompatibleClient("model-x", "secret")
    with pytest.raises(GenerationError):
        client.generate([{"role": "user", "content": "hi"}])
