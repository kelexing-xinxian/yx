"""Tests for resilient environment parsing helpers."""

from config import settings


def test_env_int_falls_back_on_invalid_value(monkeypatch):
    monkeypatch.setenv("BAD_INT_FOR_TEST", "not-a-number")

    assert settings._env_int("BAD_INT_FOR_TEST", 42) == 42


def test_env_bool_accepts_common_truthy_values(monkeypatch):
    monkeypatch.setenv("BOOL_FOR_TEST", "yes")

    assert settings._env_bool("BOOL_FOR_TEST", False) is True


def test_env_bool_uses_default_for_empty_value(monkeypatch):
    monkeypatch.setenv("EMPTY_BOOL_FOR_TEST", " ")

    assert settings._env_bool("EMPTY_BOOL_FOR_TEST", True) is True
