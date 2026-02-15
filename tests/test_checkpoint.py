"""Tests for checkpoint management utilities."""

import os
import tempfile

import pytest

from src.training.checkpoint import (
    create_experiment_dir,
    list_experiments,
)


class TestCreateExperimentDir:
    """Tests for experiment directory creation."""

    def test_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_dir = create_experiment_dir(tmpdir, "TestExperiment")
            assert os.path.isdir(exp_dir)
            assert "TestExperiment" in exp_dir

    def test_unique_timestamps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir1 = create_experiment_dir(tmpdir, "Exp")
            dir2 = create_experiment_dir(tmpdir, "Exp")
            # Both should exist (timestamped)
            assert os.path.isdir(dir1)
            assert os.path.isdir(dir2)


class TestListExperiments:
    """Tests for experiment listing."""

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = list_experiments(tmpdir)
            assert result == []

    def test_nonexistent_dir(self):
        result = list_experiments("/nonexistent/path")
        assert result == []

    def test_lists_experiments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_dir = os.path.join(tmpdir, "Cartpole_01-12-00-00")
            os.makedirs(exp_dir)
            result = list_experiments(tmpdir)
            assert len(result) == 1
            assert result[0]["name"] == "Cartpole_01-12-00-00"
