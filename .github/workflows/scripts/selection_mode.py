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

"""Decide the select-tests mode: recommended / all / none.

Decision core of the "Decide test selection mode" step in pr_test.yaml's
select-tests job. The step passes the label facts and the path-filter
categories as environment variables; this script writes ``mode`` (and, for
the recommended/none modes, ``coverage_paths``) to the GITHUB_OUTPUT file
and prints the one-line selection summary for the run log.

Modes:
  all         - main2main, or any PR that changes the CI pipeline logic
                itself: the precise recommendation can no longer be trusted.
  recommended - ready-precise or an unlabeled PR, with coverage paths. A
                ut_relevant diff appends the cpu-ut alias to those paths
                first, so the CPU UT suite runs with the same mechanism as
                any recommended target.
  none        - ready-precise or unlabeled, but the diff recommends no
                tests and ut_relevant is not set.

Environment variables:
  HAS_MAIN2MAIN, HAS_READY_PRECISE, HAS_READY_A5   (pre-commit outputs)
  CI_PIPELINE_LOGIC, UT_RELEVANT, SRC              (pre-commit outputs)
  RECOMMEND_RESULT, COVERAGE_PATHS                 (recommend-tests outputs)

The branch semantics are pinned by ``tests/test_selection_mode.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping

CPU_UT_ALIAS = "cpu-ut"


def has_no_run_label(env: Mapping[str, str]) -> bool:
    """No main2main / ready-precise / ready-a5 anywhere on the PR.

    Other labels (module, ci-run, skip_ci) do not count: this path selects
    the recommendation so CPU UT can run, and never starts E2E.
    """
    return (
        env.get("HAS_MAIN2MAIN") != "true"
        and env.get("HAS_READY_PRECISE") != "true"
        and env.get("HAS_READY_A5") != "true"
    )


def decide(env: Mapping[str, str]) -> tuple[str, str | None]:
    """Return (mode, coverage_paths); paths is None when the mode needs none.

    Exits non-zero instead of falling back to the full suite when the
    recommendation failed, and when no label branch matches (ready-a5
    alone) - the latter is a workflow bug, not a selection mode.
    """
    if env.get("HAS_MAIN2MAIN") == "true":
        # The label requests the full suite on both the verified vLLM main
        # commit and the release tag: coverage cannot be used.
        return "all", None
    if env.get("CI_PIPELINE_LOGIC") == "true":
        # The PR changes the test selection/execution pipeline logic itself.
        # Selects the full suite without requiring a label; E2E still waits
        # for ready-precise or main2main. Config-only pipeline files
        # (ci_pipeline_config, e.g. runner_label.json) keep the precise path.
        return "all", None
    if env.get("HAS_READY_PRECISE") == "true" or has_no_run_label(env):
        recommend_result = env.get("RECOMMEND_RESULT", "")
        if recommend_result != "success":
            print(
                f"::error::Coverage test recommendation did not succeed (result:"
                f" {recommend_result}); not falling back to all tests"
            )
            raise SystemExit(1)
        coverage_paths = env.get("COVERAGE_PATHS", "")
        if env.get("UT_RELEVANT") == "true":
            if coverage_paths.replace(" ", ""):
                coverage_paths = f"{coverage_paths}\n{CPU_UT_ALIAS}"
            else:
                coverage_paths = CPU_UT_ALIAS
        mode = "recommended" if coverage_paths.replace(" ", "") else "none"
        return mode, coverage_paths
    print("::error::select-tests ran without a run-enabling label; this is a workflow bug")
    raise SystemExit(1)


def write_outputs(output_path: str, mode: str, coverage_paths: str | None) -> None:
    """Write mode, and the multi-line coverage_paths heredoc when present."""
    with open(output_path, "a", encoding="utf-8") as output:
        if coverage_paths is not None:
            output.write("coverage_paths<<EOF\n")
            if coverage_paths:
                output.write(coverage_paths + "\n")
            output.write("EOF\n")
        output.write(f"mode={mode}\n")


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    """Write the selection outputs and echo the decision for the run log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=os.environ.get("GITHUB_OUTPUT"),
        help="Output file; defaults to the GITHUB_OUTPUT the runner provides.",
    )
    args = parser.parse_args(argv)
    env = env if env is not None else os.environ
    if not args.output:
        parser.error("no --output given and GITHUB_OUTPUT is not set")

    mode, coverage_paths = decide(env)
    write_outputs(args.output, mode, coverage_paths)
    print(
        f"Selection mode: {mode}"
        f" (src={env.get('SRC') or 'unknown'}"
        f" ci_pipeline_logic={env.get('CI_PIPELINE_LOGIC') or 'unknown'}"
        f" ut_relevant={env.get('UT_RELEVANT') or 'unknown'})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
