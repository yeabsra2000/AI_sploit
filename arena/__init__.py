"""ArenaSynth command-line entry point."""

from .benchmark import (
    BenchmarkError,
    BenchmarkPlan,
    BenchmarkResult,
    ContenderPlan,
    load_plan,
    run_benchmark,
)
from .cli import build_parser, main, parse_seeds
from .generate import (
    GenerationError,
    GenerationResult,
    OpenAICompatibleClient,
    build_prompt,
    extract_policy,
    generate_contender,
    install_policy,
    sanitize_name,
)

__all__ = [
    "BenchmarkError",
    "BenchmarkPlan",
    "BenchmarkResult",
    "ContenderPlan",
    "GenerationError",
    "GenerationResult",
    "OpenAICompatibleClient",
    "build_parser",
    "build_prompt",
    "extract_policy",
    "generate_contender",
    "install_policy",
    "load_plan",
    "main",
    "parse_seeds",
    "run_benchmark",
    "sanitize_name",
]
