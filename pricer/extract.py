"""Публичный API извлечения кандидатов (v2).

Baseline для сравнения: pricer.extract_legacy
"""
from __future__ import annotations

from .span_extract import (
    Candidate,
    SpanCandidate,
    candidate_type_for,
    decimal_value,
    extract_candidates,
    extract_from_text,
    extract_span_candidates,
    mag_kind,
    normalized_decimal_string,
    parse_number,
    prefer_range_upper,
)

__all__ = [
    "Candidate",
    "SpanCandidate",
    "candidate_type_for",
    "decimal_value",
    "extract_candidates",
    "extract_from_text",
    "extract_span_candidates",
    "mag_kind",
    "normalized_decimal_string",
    "parse_number",
    "prefer_range_upper",
]