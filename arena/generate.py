"""Generate, validate, and install contender policies.

The generator is provider-agnostic. You can pipe a policy in from any model or
agent, or use the built-in OpenAI-compatible client. Every policy passes the
same static contract check as the sandbox before it is written.

Model calls are outside the simulation engine; the engine stays pure.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from eval import Contender, play_match
from runner import (
    DEFAULT_TIMEOUT_MS,
    validate_policy_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = PROJECT_ROOT / "prompts" / "contender_prompt.md"
DEFAULT_OUT_DIR = PROJECT_ROOT / "contenders"
DEFAULT_OPPONENT = PROJECT_ROOT / "contenders" / "random_bot.py"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF = 1.0
RETRYABLE_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
USER_AGENT = "ai-sploit/0.1"


@dataclass(frozen=True)
class ProviderConfig:
    """Defaults for a built-in OpenAI-compatible provider preset."""

    name: str
    base_url: str
    key_env: tuple[str, ...]
    model_env: tuple[str, ...]
    default_model: str | None = None
    requires_key: bool = True


PROVIDERS: dict[str, ProviderConfig] = {
    "openai": ProviderConfig(
        name="openai",
        base_url=DEFAULT_BASE_URL,
        key_env=("ARENA_API_KEY", "OPENAI_API_KEY"),
        model_env=("ARENA_MODEL",),
    ),
    "gemini": ProviderConfig(
        name="gemini",
        base_url=GEMINI_BASE_URL,
        key_env=("ARENA_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        model_env=("ARENA_MODEL", "GEMINI_MODEL"),
        default_model="gemini-flash-lite-latest",
    ),
    "groq": ProviderConfig(
        name="groq",
        base_url=GROQ_BASE_URL,
        key_env=("ARENA_API_KEY", "GROQ_API_KEY"),
        model_env=("ARENA_MODEL", "GROQ_MODEL"),
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url=OPENROUTER_BASE_URL,
        key_env=("ARENA_API_KEY", "OPENROUTER_API_KEY"),
        model_env=("ARENA_MODEL", "OPENROUTER_MODEL"),
    ),
    "ollama": ProviderConfig(
        name="ollama",
        base_url=OLLAMA_BASE_URL,
        key_env=("ARENA_API_KEY",),
        model_env=("ARENA_MODEL", "OLLAMA_MODEL"),
        requires_key=False,
    ),
}
PROVIDER_NAMES = tuple(PROVIDERS)


def _first_env(names: Sequence[str]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
FENCE_PATTERN = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL)

OBSERVATION_CONTRACT = """\
Observation and metadata contract:

obs = {
  "tick": int, "agent_id": int, "vision_radius": int,
  "arena": {"width": int, "height": int},
  "rule": str, "rule_effects": dict, "shift_interval": int,
  "self": {"id", "x", "y", "health", "energy", "score", "alive"},
  "grid": {
    "x0": int, "y0": int, "width": int, "height": int,
    "rows": [str, ...],   # '#' wall, '.' floor, 'R' resource
  },
  "agents": [{"id", "x", "y", "health", "energy", "score"}],
  "resources": [{"x", "y", "amount"}],
}

meta = {
  "tick": int, "max_ticks": int, "seed": int, "agent_id": int,
  "arena": {"width": int, "height": int}, "vision_radius": int,
  "active_rule": str, "shift_interval": int, "rule_effects": dict,
}

Rules may shift mid-match (standard, gold_rush, frenzy, famine, bloom). Use
obs["rule"] or meta["active_rule"] and rule_effects to adapt.
The grid window may be smaller than the arena. Coordinates are absolute.
Agents and resources are only present when visible. Never index outside the
grid rows. Return plain dicts, never custom classes.
"""


class GenerationError(ValueError):
    """Raised when a policy cannot be generated, validated, or installed."""


@dataclass(frozen=True)
class GenerationResult:
    name: str
    path: Path
    provider: str
    model: str | None
    smoke: dict | None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "provider": self.provider,
            "model": self.model,
            "smoke": self.smoke,
        }


def sanitize_name(name: str) -> str:
    """Validate a contender file stem."""
    if not NAME_PATTERN.match(name):
        raise GenerationError(
            "name must be lowercase letters, digits, and underscores, "
            "start with a letter, and be at most 64 characters"
        )
    return name


def build_prompt(name: str, strategy: str = "") -> str:
    """Build the full generation prompt, including the observation contract."""
    template = PROMPT_PATH.read_text(encoding="utf-8-sig").strip()
    strategy_text = strategy.strip() or "a sound, adaptive strategy"
    return (
        f"{template}\n\n"
        f"Contender name: {name}\n"
        f"Strategy focus: {strategy_text}\n\n"
        f"{OBSERVATION_CONTRACT}\n"
        "Return one fenced ```python code block containing the complete file."
    )


def generate_messages(name: str, strategy: str = "") -> list[dict]:
    prompt = build_prompt(name, strategy)
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": f"Write the complete policy file for {name}.",
        },
    ]


def extract_policy(text: str) -> str:
    """Extract a policy from a model response.

    Accepts exactly one fenced code block. If there are no fences, the whole
    text is returned and the static validator decides whether it is usable.
    """
    if not isinstance(text, str) or not text.strip():
        raise GenerationError("model returned no text")

    text = text.lstrip("\ufeff")
    blocks = FENCE_PATTERN.findall(text)
    if len(blocks) > 1:
        raise GenerationError(
            f"expected one fenced code block, found {len(blocks)}"
        )

    source = blocks[0] if blocks else text
    source = source.strip()
    if not source:
        raise GenerationError("policy source is empty")
    if not source.endswith("\n"):
        source += "\n"
    return source


def _policy_path(name: str, out_dir: str | os.PathLike[str]) -> Path:
    return Path(out_dir) / f"{sanitize_name(name)}.py"


def install_policy(
    source: str,
    name: str,
    *,
    out_dir: str | os.PathLike[str] = DEFAULT_OUT_DIR,
    force: bool = False,
) -> Path:
    """Validate ``source`` and atomically write it to ``out_dir/name.py``."""
    source = source.lstrip("\ufeff")
    destination = _policy_path(name, out_dir)
    if destination.exists() and not force:
        raise GenerationError(
            f"{destination} already exists (pass --force to overwrite)"
        )

    validate_policy_source(source, filename=destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)

    handle, temporary = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}-",
        suffix=".py.tmp",
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
            file.write(source)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


class OpenAICompatibleClient:
    """Minimal chat-completions client for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff: float = DEFAULT_RETRY_BACKOFF,
    ) -> None:
        if not model:
            raise GenerationError("model is required")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise GenerationError("timeout must be a positive number")
        if max_tokens <= 0:
            raise GenerationError("max_tokens must be positive")
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, int)
            or max_retries < 0
        ):
            raise GenerationError("max_retries must be a non-negative integer")
        if (
            isinstance(retry_backoff, bool)
            or not isinstance(retry_backoff, (int, float))
            or not math.isfinite(retry_backoff)
            or retry_backoff < 0
        ):
            raise GenerationError("retry_backoff must be a non-negative number")

        self.model = model
        self.api_key = api_key or None
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_backoff = float(retry_backoff)

    @classmethod
    def from_env(
        cls,
        *,
        provider: str = "openai",
        model: str | None = None,
        base_url: str | None = None,
    ) -> "OpenAICompatibleClient":
        provider_name = (provider or "openai").strip().lower()
        config = PROVIDERS.get(provider_name)
        if config is None:
            choices = ", ".join(PROVIDER_NAMES)
            raise GenerationError(
                f"unknown provider {provider!r} (choose from {choices})"
            )

        api_key = _first_env(config.key_env)
        if config.requires_key and not api_key:
            env_names = " or ".join(config.key_env)
            raise GenerationError(
                f"set {env_names} to call the {config.name} provider"
            )
        resolved_model = (
            model or _first_env(config.model_env) or config.default_model
        )
        if not resolved_model:
            raise GenerationError("set --model or ARENA_MODEL to choose a model")
        resolved_base = (
            base_url
            or os.environ.get("ARENA_BASE_URL")
            or config.base_url
        )
        timeout = DEFAULT_REQUEST_TIMEOUT
        raw_timeout = os.environ.get("ARENA_REQUEST_TIMEOUT")
        if raw_timeout:
            try:
                timeout = float(raw_timeout)
            except ValueError as exc:
                raise GenerationError(
                    "ARENA_REQUEST_TIMEOUT must be a positive number"
                ) from exc
            if not math.isfinite(timeout) or timeout <= 0:
                raise GenerationError(
                    "ARENA_REQUEST_TIMEOUT must be a positive number"
                )
        return cls(
            resolved_model,
            api_key,
            base_url=resolved_base,
            timeout=timeout,
        )

    def payload(self, messages: Sequence[dict]) -> dict:
        return {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def generate(self, messages: Sequence[dict]) -> str:
        body = json.dumps(self.payload(messages)).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )

        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout
                ) as response:
                    raw = response.read(2_000_000)
                break
            except urllib.error.HTTPError as exc:
                if (
                    exc.code in RETRYABLE_HTTP_STATUS
                    and attempt < self.max_retries
                ):
                    delay = self.retry_backoff * (2 ** attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise GenerationError(
                    f"model request failed with HTTP {exc.code}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise GenerationError(f"model request failed: {exc}") from exc

        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GenerationError("model returned an unexpected response shape") from exc

        if not isinstance(content, str) or not content.strip():
            raise GenerationError("model returned empty content")
        return content


def smoke_test(
    policy_path: str | os.PathLike[str],
    opponent: str | os.PathLike[str],
    *,
    name: str | None = None,
    seed: int = 1,
    max_ticks: int = 60,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    shift_interval: int = 0,
) -> dict:
    opponent_path = Path(opponent)
    if not opponent_path.is_file():
        raise GenerationError(f"opponent not found: {opponent}")

    policy_name = name or Path(policy_path).stem
    opponent_name = opponent_path.stem
    if opponent_name == policy_name:
        opponent_name = f"{opponent_name}_opponent"

    record = play_match(
        Contender(policy_name, Path(policy_path)),
        Contender(opponent_name, opponent_path),
        seed=seed,
        max_ticks=max_ticks,
        timeout_ms=timeout_ms,
        shift_interval=shift_interval,
    )
    return record.to_dict()


def generate_contender(
    name: str,
    *,
    strategy: str = "",
    source: str | None = None,
    client: OpenAICompatibleClient | None = None,
    out_dir: str | os.PathLike[str] = DEFAULT_OUT_DIR,
    force: bool = False,
    seed: int = 1,
    opponent: str | os.PathLike[str] = DEFAULT_OPPONENT,
    max_ticks: int = 60,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    shift_interval: int = 0,
    run_smoke: bool = True,
    require_clean: bool = False,
) -> GenerationResult:
    """Generate or accept a policy, validate it, optionally smoke-test, install."""
    name = sanitize_name(name)
    if source is None:
        if client is None:
            raise GenerationError("provide source text or a model client")
        source = client.generate(generate_messages(name, strategy))

    policy = extract_policy(source)
    validate_policy_source(policy, filename=f"{name}.py")

    destination = _policy_path(name, out_dir)
    if destination.exists() and not force:
        raise GenerationError(
            f"{destination} already exists (pass --force to overwrite)"
        )

    smoke: dict | None = None
    if run_smoke:
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(
            dir=destination.parent,
            prefix=f".{name}-smoke-",
            suffix=".py",
        )
        temporary_path = Path(temporary)
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
                file.write(policy)
            smoke = smoke_test(
                temporary_path,
                opponent,
                name=name,
                seed=seed,
                max_ticks=max_ticks,
                timeout_ms=timeout_ms,
                shift_interval=shift_interval,
            )
        finally:
            temporary_path.unlink(missing_ok=True)

        if require_clean and smoke["violations"]:
            raise GenerationError(
                "smoke match produced "
                f"{len(smoke['violations'])} violation(s); policy not installed"
            )

    path = install_policy(policy, name, out_dir=out_dir, force=force)
    provider = "model" if client is not None else "external"
    return GenerationResult(
        name=name,
        path=path,
        provider=provider,
        model=client.model if client is not None else None,
        smoke=smoke,
    )
