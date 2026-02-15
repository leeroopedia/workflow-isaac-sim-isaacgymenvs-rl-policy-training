"""Tests for utility functions."""

import pytest

from src.utils.helpers import flatten_dict, set_seed


class TestFlattenDict:
    """Tests for the flatten_dict utility."""

    def test_empty_dict(self):
        assert flatten_dict({}) == {}

    def test_flat_dict(self):
        d = {"a": 1, "b": 2}
        assert flatten_dict(d) == {"a": 1, "b": 2}

    def test_nested_dict(self):
        d = {"a": {"b": 1, "c": 2}}
        assert flatten_dict(d) == {"a.b": 1, "a.c": 2}

    def test_deeply_nested(self):
        d = {"a": {"b": {"c": 3}}}
        assert flatten_dict(d) == {"a.b.c": 3}

    def test_custom_separator(self):
        d = {"a": {"b": 1}}
        assert flatten_dict(d, separator="/") == {"a/b": 1}

    def test_mixed_nesting(self):
        d = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
        expected = {"a": 1, "b.c": 2, "b.d.e": 3}
        assert flatten_dict(d) == expected


class TestSetSeed:
    """Tests for the set_seed utility."""

    def test_explicit_seed(self):
        result = set_seed(42)
        assert result == 42

    def test_random_seed(self):
        result = set_seed(-1)
        assert 0 <= result < 10000

    def test_deterministic_random(self):
        result = set_seed(-1, torch_deterministic=True)
        assert result == 42

    def test_rank_offset(self):
        result = set_seed(42, rank=3)
        assert result == 45
