"""Phase 0 smoke tests: the package imports and configuration behaves."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT, Settings


def make(**overrides) -> Settings:
    # Ignore any local .env so tests are reproducible (edge case P0-04).
    return Settings(_env_file=None, **overrides)


def test_defaults_load_without_env_file():
    s = make()
    assert s.llm_model == "openai/gpt-oss-120b"
    assert s.llm_temperature == 0.2
    assert s.llm_force_ipv4 is False
    assert s.llm_max_retries == 2
    assert s.llm_reasoning_effort == "low"
    assert s.candidate_k == 25
    assert s.default_top_n == 5
    assert (s.budget_low_max, s.budget_medium_max) == (500, 1500)


def test_data_paths_are_absolute_and_under_project_root():
    s = make()
    for p in (s.data_path, s.metadata_path, s.raw_data_dir):
        assert p.is_absolute()
        assert PROJECT_ROOT in p.parents


def test_relative_data_path_resolved_from_project_root():
    s = make(data_path=Path("data/processed/x.parquet"))
    assert s.data_path == (PROJECT_ROOT / "data" / "processed" / "x.parquet").resolve()


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_temperature": 3},           # P0-05: out of range
        {"llm_temperature": "hot"},       # P0-05: bad type
        {"llm_reasoning_effort": "max"},  # P0-05: bad enum
        {"llm_max_retries": 9},
        {"candidate_k": "abc"},           # P0-05: bad type
        {"candidate_k": 0},
        {"default_top_n": 11},
        {"budget_low_max": 2000},         # low >= medium
        {"default_top_n": 10, "candidate_k": 5},
    ],
)
def test_invalid_config_fails_fast(overrides):
    with pytest.raises(ValidationError):
        make(**overrides)


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("CANDIDATE_K", "30")
    s = make()
    assert s.llm_temperature == 0.5
    assert s.candidate_k == 30


def test_api_key_is_optional_and_never_shown(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert make().groq_api_key is None

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret")
    s = make()
    assert s.groq_api_key.get_secret_value() == "gsk_test_secret"
    assert "gsk_test_secret" not in repr(s)


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_api_key_is_no_key(monkeypatch, blank):
    monkeypatch.setenv("GROQ_API_KEY", blank)
    assert make().groq_api_key is None


def test_llm_api_key_alias(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "gsk_alias")
    assert make().groq_api_key.get_secret_value() == "gsk_alias"


def test_project_folders_exist():
    for folder in ("app", "ingestion", "ui", "tests", "data/raw", "data/processed"):
        assert (PROJECT_ROOT / folder).is_dir(), folder
