"""Generate, validate, and install contender policies.

The generator is provider-agnostic. You can pipe a policy in from any model or
agent, or use the built-in OpenAI-compatible client. Every policy passes the
same static contract check as the sandbox before it is written.

Model calls are outside the simulation engine; the engine stays pure.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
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
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> None:
        if not model:
            raise GenerationError("model is required")
        if not api_key:
            raise GenerationError("API key is required")
        if timeout <= 0:
            raise GenerationError("timeout must be positive")
        if max_tokens <= 0:
            raise GenerationError("max_tokens must be positive")

        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
    ) -> "OpenAICompatibleClient":
        api_key = os.environ.get("ARENA_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise GenerationError(
                "set ARENA_API_KEY (or OPENAI_API_KEY) to call a model"
            )
        resolved_model = model or os.environ.get("ARENA_MODEL")
        if not resolved_model:
            raise GenerationError("set --model or ARENA_MODEL to choose a model")
        resolved_base = (
            base_url or os.environ.get("ARENA_BASE_URL") or DEFAULT_BASE_URL
        )
        return cls(resolved_model, api_key, base_url=resolved_base)

    def payload(self, messages: Sequence[dict]) -> dict:
        return {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def generate(self, messages: Sequence[dict]) -> str:
        body = json.dumps(self.payload(messages)).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read(2_000_000)
        except urllib.error.HTTPError as exc:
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
