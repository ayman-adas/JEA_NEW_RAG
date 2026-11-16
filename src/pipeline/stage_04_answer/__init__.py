"""Stage 04: citation cards for verified answers (composition lives in ``src.assistant``)."""

from src.pipeline.stage_04_answer.citations import best_snippet, build_citations, cited_numbers

__all__ = ["best_snippet", "build_citations", "cited_numbers"]
