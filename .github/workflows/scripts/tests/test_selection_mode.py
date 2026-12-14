#
# Copyright (c) 2026 vLLM Ascend contributors.
# Licensed under the Apache License, Version 2.0.
#
"""Unit tests for .github/workflows/scripts/selection_mode.py."""

import pytest
import selection_mode


def base_env(**overrides):
    """A labeled ready-precise run with a non-empty recommendation."""
    env = {
        "HAS_MAIN2MAIN": "false",
        "HAS_READY_PRECISE": "true",
        "HAS_READY_A5": "false",
        "CI_PIPELINE_LOGIC": "false",
        "SRC": "true",
        "RECOMMEND_RESULT": "success",
        "COVERAGE_PATHS": "tests/e2e/pull_request/test_x.py",
        "UT_RELEVANT": "false",
    }
    env.update(overrides)
    return env


def run_decide(env):
    return selection_mode.decide(env)


def test_main2main_selects_full_suite_without_paths():
    assert run_decide(base_env(HAS_MAIN2MAIN="true")) == ("all", None)


def test_pipeline_logic_selects_full_suite_even_unlabeled():
    env = base_env(
        CI_PIPELINE_LOGIC="true",
        HAS_READY_PRECISE="false",
    )
    assert run_decide(env) == ("all", None)


def test_failed_recommendation_errors_instead_of_falling_back():
    """A failed coverage run must never silently widen to the full suite."""
    with pytest.raises(SystemExit) as excinfo:
        run_decide(base_env(RECOMMEND_RESULT="failure"))
    assert excinfo.value.code == 1


def test_ready_a5_alone_is_a_workflow_bug():
    """The label combination that select-tests' job if already excludes."""
    with pytest.raises(SystemExit) as excinfo:
        run_decide(base_env(HAS_READY_PRECISE="false", HAS_READY_A5="true", HAS_MAIN2MAIN="false"))
    assert excinfo.value.code == 1


class TestUtRelevantAlias:
    """A ut_relevant diff appends the cpu-ut alias to the recommendation."""

    def test_alias_appended_after_existing_paths(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="true"))
        assert mode == "recommended"
        assert paths == "tests/e2e/pull_request/test_x.py\ncpu-ut"

    def test_alias_alone_when_recommendation_is_empty(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="true", COVERAGE_PATHS=""))
        assert (mode, paths) == ("recommended", "cpu-ut")

    def test_no_alias_without_ut_relevant(self):
        mode, paths = run_decide(base_env(UT_RELEVANT="false"))
        assert (mode, paths) == ("recommended", "tests/e2e/pull_request/test_x.py")

    def test_empty_recommendation_without_ut_relevant_selects_none(self):
        assert run_decide(base_env(COVERAGE_PATHS="", UT_RELEVANT="false")) == (
            "none",
            "",
        )


def test_outputs_contain_heredoc_and_mode(tmp_path):
    """The GITHUB_OUTPUT block: coverage_paths heredoc first, then mode."""
    output = tmp_path / "github_output.txt"
    selection_mode.write_outputs(str(output), "recommended", "tests/x.py\ncpu-ut")
    assert output.read_text() == ("coverage_paths<<EOF\ntests/x.py\ncpu-ut\nEOF\nmode=recommended\n")


def test_outputs_skip_paths_block_for_full_suite(tmp_path):
    """mode=all never emits a coverage_paths output, like the bash did."""
    output = tmp_path / "github_output.txt"
    selection_mode.write_outputs(str(output), "all", None)
    assert output.read_text() == "mode=all\n"
