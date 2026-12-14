#!/usr/bin/env python3
#
# Copyright (c) 2026 vLLM Ascend contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Produce the ci-gate verdict: aggregate every gate problem, then decide once.

This script is the decision core of the "Check all required jobs" step in
pr_test.yaml's gate job. The workflow step passes the job results, test
selection outputs, path-filter categories, in-job step outcomes and label
facts as environment variables; this script prints one ::error:: line per
gate problem, writes all reasons to ``--failure-file`` for the comment bot,
and exits non-zero when the gate fails.

The verdict semantics are pinned by ``tests/test_ci_gate.py``; changing a
branch here means updating that file in the same commit.

Environment variables (all optional; "" means unset):

Job results and selection outputs:
  PRE_COMMIT_RESULT, CPU_UT_RESULT, SELECT_TESTS_RESULT,
  RUN_SELECTED_TESTS_RESULT, RUN_SELECTED_TESTS_A5_RESULT,
  HAS_TESTS, HAS_UT, HAS_TESTS_A5            (raw select-tests outputs)
  SRC_FILTER, CI_PIPELINE_LOGIC_FILTER, CI_PIPELINE_CONFIG, UT_RELEVANT,
  SELECTION_SOURCE, MATCHED_MODULES, COVERAGE_CONFIG_ERRORS
Gate step outcomes and waiver facts:
  CODEOWNERS_COVERAGE_OUTCOME, CODEOWNERS_APPROVALS_OUTCOME,
  BASE_CHECKOUT_OUTCOME, REVERT_VERIFIED_LABEL_EVENT
Label facts (defined once as pre-commit outputs in pr_test.yaml):
  HAS_MAIN2MAIN, HAS_READY_PRECISE, HAS_READY_A5
Summary-only facts:
  VLLM_TARGET, VLLM_REF
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

RUN_SELECTED_TESTS_TIMEOUT_NOTE = "'cancelled' means a job timed out or was cancelled"


def add_reason(reasons: list[str], reason: str) -> None:
    """Report one gate problem: to the log for the reviewer, to the list."""
    reasons.append(reason)
    print(f"::error::{reason}")


def confirm_waiver(waiver_script: str) -> bool:
    """Re-verify the revert waiver under a manual rerun of the original event."""
    completed = subprocess.run([sys.executable, waiver_script, "--confirm"], check=False)
    return completed.returncode == 0


def handle_waiver(env: Mapping[str, str], reasons: list[str], waiver_script: str) -> int | None:
    """Return the exit code for a waiver run, or None for a regular run.

    This branch is self-contained, like the bash it replaces: a verified
    waiver exits green immediately; an unverifiable one reports exactly one
    reason and exits - neither falls through to the regular verdict logic.
    """
    verified_label_event = env.get("REVERT_VERIFIED_LABEL_EVENT", "")
    if not verified_label_event:
        return None
    base_checkout_outcome = env.get("BASE_CHECKOUT_OUTCOME", "")
    if base_checkout_outcome == "success" and confirm_waiver(waiver_script):
        print("::notice::Skipping repository CI for a revert PR with skip_ci.")
        return 0
    add_reason(reasons, "Could not verify skip_ci on this revert PR. Start a fresh CI run.")
    return 1


def print_summary(env: Mapping[str, str]) -> None:
    """Echo every input the verdict was built from, for the run log."""
    selection_result = env.get("SELECT_TESTS_RESULT", "")
    print("=== CI Gate Summary ===")
    print(f"pre-commit: {env.get('PRE_COMMIT_RESULT', '')}")
    print(f"cpu-ut: {env.get('CPU_UT_RESULT', '')}")
    print(f"has_ut: {env.get('HAS_UT', '')}")
    print(f"ut_relevant: {env.get('UT_RELEVANT', '')}")
    print(f"src filter: {env.get('SRC_FILTER', '')}")
    print(f"ci_pipeline_logic filter: {env.get('CI_PIPELINE_LOGIC_FILTER', '')}")
    print(f"ci_pipeline_config filter: {env.get('CI_PIPELINE_CONFIG', '')}")
    print(f"vllm target: {env.get('VLLM_TARGET', '')} (ref: {env.get('VLLM_REF', '')})")
    print(f"select-tests: {selection_result} (source: {env.get('SELECTION_SOURCE') or 'unknown'})")
    print(f"has_tests: {'true' if env.get('HAS_TESTS') == 'true' else 'false'}")
    print(f"has_tests_a5: {'true' if env.get('HAS_TESTS_A5') == 'true' else 'false'}")
    print(
        "labels: "
        f"main2main={env.get('HAS_MAIN2MAIN', '')} "
        f"ready-precise={env.get('HAS_READY_PRECISE', '')} "
        f"ready-a5={env.get('HAS_READY_A5', '')}"
    )
    matched_modules = env.get("MATCHED_MODULES", "")
    if selection_result == "success" and matched_modules.strip():
        print(f"matched_modules: {matched_modules}")


def report_pre_commit(env: Mapping[str, str], reasons: list[str]) -> None:
    """pre-commit failing hides every downstream result: report it alone."""
    if env.get("PRE_COMMIT_RESULT") != "success":
        add_reason(
            reasons,
            "pre-commit failed (lint / markdownlint / mypy / gitleaks). Open the "
            "failed 'pre-commit' job above, fix the reported issues in your PR, and "
            "push again. No test label is needed for this failure.",
        )


def report_cpu_ut(env: Mapping[str, str], reasons: list[str]) -> None:
    """cpu-ut result is only meaningful when pre-commit succeeded.

    A skipped cpu-ut is success for the gate when the selection did not
    include UT; ut_relevant is already part of that selection.
    """
    if env.get("PRE_COMMIT_RESULT") != "success":
        return
    cpu_ut_result = env.get("CPU_UT_RESULT", "")
    has_ut = env.get("HAS_UT", "")
    if (has_ut == "true" and cpu_ut_result != "success") or cpu_ut_result == "failure":
        add_reason(
            reasons,
            "cpu-ut failed. Open the failed 'cpu-ut' job above, fix the failing test(s) and push again.",
        )


def report_codeowners(env: Mapping[str, str], reasons: list[str]) -> None:
    """The CODEOWNERS gate runs unconditionally (including /run-triggered runs).

    ci-gate is the merge gate's last checkpoint, so a missing owner approval
    must surface here no matter how the run was requested - a green gate
    without owner sign-off would let the PR merge through the required
    check. Reported after pre-commit/cpu-ut so a lint or UT failure does not
    drown it in the same rerun cycle (PR #22133).
    """
    if env.get("PRE_COMMIT_RESULT") != "success":
        return
    coverage_outcome = env.get("CODEOWNERS_COVERAGE_OUTCOME", "")
    approvals_outcome = env.get("CODEOWNERS_APPROVALS_OUTCOME", "")
    if coverage_outcome != "success" or approvals_outcome != "success":
        add_reason(
            reasons,
            "CODEOWNERS approval gate failed: at least one changed file has no "
            "approval from its owner(s). Open the 'CODEOWNERS' steps above to see "
            "which files are missing approvals and who can approve.",
        )


def report_selection_skipped(env: Mapping[str, str], reasons: list[str]) -> None:
    """select-tests skips only for ready-a5-alone runs: decide what that means.

    Docs-only skips pass; source changes still need a run-enabling label.
    """
    src = env.get("SRC_FILTER", "")
    ci_pipeline_logic = env.get("CI_PIPELINE_LOGIC_FILTER", "")
    if src != "true" and ci_pipeline_logic != "true":
        print("::notice::No source paths changed; precision tests are not required for this PR.")
        return
    add_reason(
        reasons,
        f"This PR touches source code (src={src}, ci_pipeline_logic={ci_pipeline_logic}),"
        " so precision/full tests are required before merge. Fix: a maintainer adds"
        " the 'ready-precise' label; the workflow reruns automatically once the label"
        " is added.",
    )


def report_selection_failed(env: Mapping[str, str], reasons: list[str]) -> None:
    """Surface the coverage-config items first, then the generic pointer."""
    coverage_errors = env.get("COVERAGE_CONFIG_ERRORS", "")
    for coverage_error in coverage_errors.splitlines():
        if coverage_error:
            add_reason(reasons, coverage_error)
    add_reason(
        reasons,
        "select-tests failed. Open the failed 'select-tests' job above to see which"
        " step failed (checkout/rebase, coverage config validation, or test"
        " selection).",
    )


def validate_selection_outputs(env: Mapping[str, str], reasons: list[str]) -> None:
    """Only explicit true/false values are valid; missing must not mean no tests.

    Adds a reason per unusable output but does not gate the branches below:
    they compare against 'true' explicitly, so an unusable value fails the
    gate through the reported reason alone instead of silently meaning
    "no tests selected".
    """
    for key in ("HAS_TESTS", "HAS_UT", "HAS_TESTS_A5"):
        value = env.get(key, "")
        if value not in ("true", "false"):
            add_reason(reasons, f"Invalid or missing {key.lower()} output: '{value}'")


def report_unlabeled(env: Mapping[str, str], reasons: list[str]) -> None:
    """Unlabeled runs already executed the recommendation and CPU UT.

    E2E is skipped on purpose; source and CI-pipeline changes still cannot
    merge until a label actually runs E2E.
    """
    src = env.get("SRC_FILTER", "")
    ci_pipeline_logic = env.get("CI_PIPELINE_LOGIC_FILTER", "")
    if src == "true" or ci_pipeline_logic == "true":
        add_reason(
            reasons,
            f"This PR touches source code (src={src}, ci_pipeline_logic={ci_pipeline_logic}),"
            " so precision/full tests are required before merge. Recommended tests and"
            " CPU UT already ran; E2E did not. Fix: a maintainer adds the"
            " 'ready-precise' label; the workflow reruns automatically once the label"
            " is added.",
        )
    else:
        print("::notice::No run-enabling label; recommended tests and CPU UT ran, E2E was not executed.")


def report_npu_e2e(env: Mapping[str, str], reasons: list[str]) -> None:
    """Judge the E2E suites a labeled run selected: main+release and A5.

    A job that exceeds timeout-minutes is reported by GitHub as 'cancelled',
    not 'failure' (the selected-tests job timeout defaults to 120 minutes in
    _selected_tests.yaml), so anything short of success blocks merge.
    """
    if env.get("HAS_TESTS") == "true":
        tests_result = env.get("RUN_SELECTED_TESTS_RESULT", "")
        print(f"run-selected-tests: {tests_result}")
        if tests_result != "success":
            suite = (
                "'main2main' dual-version E2E suite"
                if env.get("HAS_MAIN2MAIN") == "true"
                else "'ready-precise' selected tests"
            )
            per_version = " (one per vLLM version)" if env.get("HAS_MAIN2MAIN") == "true" else ""
            add_reason(
                reasons,
                f"The {suite} ended as '{tests_result}', expected 'success'"
                f" ({RUN_SELECTED_TESTS_TIMEOUT_NOTE}). Open the failed job(s) inside"
                f" the run-selected-tests matrix above{per_version} and fix the"
                " failing test(s) or the code change that broke them.",
            )
    if env.get("HAS_TESTS_A5") == "true":
        a5_result = env.get("RUN_SELECTED_TESTS_A5_RESULT", "")
        print(f"run-selected-tests-a5: {a5_result}")
        if a5_result == "skipped" and env.get("HAS_READY_A5") != "true":
            print("::notice::run-selected-tests-a5 was skipped because ready-a5 is not set")
        elif a5_result != "success":
            add_reason(
                reasons,
                f"The A5 test suite ended as '{a5_result}', expected 'success'"
                f" ({RUN_SELECTED_TESTS_TIMEOUT_NOTE}). Open the"
                " run-selected-tests-a5 job above for details.",
            )


def collect_reasons(env: Mapping[str, str]) -> list[str]:
    """Aggregate every gate problem before deciding; the verdict comes later."""
    reasons: list[str] = []
    pre_commit_result = env.get("PRE_COMMIT_RESULT", "")
    selection_result = env.get("SELECT_TESTS_RESULT", "")

    report_pre_commit(env, reasons)
    report_cpu_ut(env, reasons)
    report_codeowners(env, reasons)

    if pre_commit_result == "success":
        if selection_result == "skipped":
            report_selection_skipped(env, reasons)
        elif selection_result != "success":
            report_selection_failed(env, reasons)
        else:
            validate_selection_outputs(env, reasons)
            has_main2main = env.get("HAS_MAIN2MAIN") == "true"
            has_ready_precise = env.get("HAS_READY_PRECISE") == "true"
            if not has_main2main and not has_ready_precise:
                report_unlabeled(env, reasons)
            else:
                report_npu_e2e(env, reasons)
    return reasons


def write_failure_file(path: str, reasons: list[str]) -> None:
    """One comment lists every problem; the comment bot posts (or updates) it."""
    Path(path).write_text("\n".join(reasons) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Exit 0 only when every gate check passed (or a waiver was re-verified)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--failure-file",
        required=True,
        help="Where all gate reasons are written for the comment bot.",
    )
    parser.add_argument(
        "--waiver-script",
        default=str(Path(__file__).resolve().parent / "revert_waiver.py"),
        help="revert_waiver.py location; overridable for tests.",
    )
    args = parser.parse_args(argv)
    env = env if env is not None else os.environ

    failure_file = Path(args.failure_file)
    failure_file.unlink(missing_ok=True)
    reasons: list[str] = []

    waiver_exit = handle_waiver(env, reasons, args.waiver_script)
    if waiver_exit is not None:
        if reasons:
            write_failure_file(args.failure_file, reasons)
        return waiver_exit

    print_summary(env)
    reasons = collect_reasons(env)

    if reasons:
        write_failure_file(args.failure_file, reasons)
        print(f"=== CI Gate: FAILED ({len(reasons)} problem(s)) ===")
        return 1

    print("=== CI Gate: PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
