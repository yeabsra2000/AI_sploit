"""AI Sploit command-line entry point."""

from .benchmark import (
    BenchmarkError,
    BenchmarkPlan,
    BenchmarkResult,
    ContenderPlan,
    load_plan,
    run_benchmark,
)
from .cli import build_parser, main, parse_seeds
from .evolve import (
    EvolutionError,
    EvolutionGeneration,
    EvolutionResult,
    build_revision_messages,
    contender_feedback,
    run_evolution,
)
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
from .highlights import (
    HighlightEntry,
    HighlightError,
    HighlightResult,
    build_gallery_html,
    build_highlight_reel,
    extract_tournament_report,
    select_matches,
)

__all__ = [
    "BenchmarkError",
    "BenchmarkPlan",
    "BenchmarkResult",
    "ContenderPlan",
    "EvolutionError",
    "EvolutionGeneration",
    "EvolutionResult",
    "GenerationError",
    "GenerationResult",
    "HighlightEntry",
    "HighlightError",
    "HighlightResult",
    "OpenAICompatibleClient",
    "build_gallery_html",
    "build_highlight_reel",
    "build_parser",
    "build_prompt",
    "build_revision_messages",
    "contender_feedback",
    "extract_policy",
    "extract_tournament_report",
    "generate_contender",
    "install_policy",
    "load_plan",
    "main",
    "parse_seeds",
    "run_benchmark",
    "run_evolution",
    "sanitize_name",
    "select_matches",
]
