#!/usr/bin/env node
/**
 * Idempotently create the ai-review labels and fixture issues.
 *
 * Requires the GitHub CLI to be authenticated with `repo` scope:
 *   node fixtures/seed.mjs
 *
 * Override the target with FIXTURE_REPO=owner/name.
 */
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = process.env.FIXTURE_REPO || "mock-vllm/mock-vllm-ascend";

const LABELS = [
  {
    name: "ai-review:actionable",
    color: "0e8a16",
    description: "Review found a concrete, actionable issue.",
  },
  {
    name: "ai-review:needs-info",
    color: "fbca04",
    description: "Review needs more information from the author.",
  },
  {
    name: "ai-review:likely-duplicate",
    color: "5319e7",
    description: "Review found a likely duplicate.",
  },
  {
    name: "ai-review:maintainer",
    color: "d93f0b",
    description: "Needs maintainer or security attention.",
  },
  {
    name: "ai-review:out-of-scope",
    color: "6c757d",
    description: "Outside the repository's review scope.",
  },
];

function gh(args, input) {
  return execFileSync("gh", args, {
    encoding: "utf8",
    input,
    stdio: ["pipe", "pipe", "pipe"],
  });
}

function api(path, { method = "GET", body } = {}) {
  const args = ["api", "-X", method, path];
  if (body !== undefined) args.push("--input", "-");
  return gh(args, body === undefined ? undefined : JSON.stringify(body));
}

function apiJson(path, options) {
  const out = api(path, options);
  return out.trim() ? JSON.parse(out) : null;
}

function ensureLabels(existing) {
  const have = new Set(existing.map((label) => label.name));
  const created = [];
  for (const label of LABELS) {
    if (have.has(label.name)) continue;
    api(`repos/${REPO}/labels`, { method: "POST", body: label });
    created.push(label.name);
  }
  return created;
}

function listIssues() {
  return apiJson(`repos/${REPO}/issues?state=all&per_page=100`).filter(
    (issue) => !issue.pull_request,
  );
}

function main() {
  const fixtures = JSON.parse(readFileSync(join(HERE, "issues.json"), "utf8"));
  const existingLabels = apiJson(`repos/${REPO}/labels?per_page=100`);
  const createdLabels = ensureLabels(existingLabels);

  const byTitle = new Map(listIssues().map((issue) => [issue.title, issue]));
  const issuesCreated = {};
  const issuesReused = {};

  for (const fixture of fixtures) {
    const found = byTitle.get(fixture.title);
    if (found) {
      issuesReused[fixture.key] = found.number;
      continue;
    }
    const issue = apiJson(`repos/${REPO}/issues`, {
      method: "POST",
      body: { title: fixture.title, body: fixture.body },
    });
    issuesCreated[fixture.key] = issue.number;
    byTitle.set(issue.title, issue);
  }

  const summary = {
    repo: REPO,
    createdAt: new Date().toISOString(),
    labelsCreated: createdLabels,
    issuesCreated,
    issuesReused,
  };
  writeFileSync(
    join(HERE, "created.json"),
    `${JSON.stringify(summary, null, 2)}\n`,
  );
  console.log(JSON.stringify(summary, null, 2));
}

main();
