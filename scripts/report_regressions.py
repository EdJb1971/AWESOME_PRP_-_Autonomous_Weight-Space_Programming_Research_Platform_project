"""Publish deduplicated T2 regression issues, only with an explicit --publish.

The scheduled workflow uses a separate hosted job with issues:write; tests and
model code never receive this permission. This command does not execute report text.
"""

import argparse
import hashlib
import json
import os
import re
import urllib.request
from pathlib import Path

from scripts.empirical_summary import cell, finite_number, read_json


def load_regressions(path: Path) -> list[dict]:
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported regression manifest")
    rows = manifest.get("regressions")
    if not isinstance(rows, list) or len(rows) > 1000:
        raise ValueError("Invalid regression list")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"test", "metric", "value", "lower", "upper"}
            or any(not isinstance(row[k], str) or not row[k] or len(row[k]) > 2000 for k in ("test", "metric"))
            or not all(finite_number(row[k]) for k in ("value", "lower", "upper"))
            or row["lower"] > row["upper"]
            or row["lower"] <= row["value"] <= row["upper"]
        ):
            raise ValueError("Invalid regression record")
    return rows


class GitHubIssues:
    def __init__(self, repository: str, token: str):
        if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repository):
            raise ValueError("Expected GitHub owner/repository")
        self.base = f"https://api.github.com/repos/{repository}/issues"
        self.token = token

    def request(self, suffix: str = "", payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self.base + suffix,
            data=data,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "WeightForge-CI",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def existing_bodies(self) -> list[str]:
        bodies = []
        for page in range(1, 11):
            issues = self.request(f"?state=open&per_page=100&page={page}")
            bodies.extend(issue.get("body") or "" for issue in issues if "pull_request" not in issue)
            if len(issues) < 100:
                return bodies
        raise RuntimeError("Too many open issues to safely deduplicate regression reports")

    def create(self, title: str, body: str) -> None:
        self.request(payload={"title": title, "body": body})


def publish(regressions: list[dict], client: GitHubIssues, run_url: str | None = None) -> int:
    if not regressions:
        return 0
    bodies = client.existing_bodies()
    created = 0
    for row in regressions:
        identity = json.dumps([row["test"], row["metric"]], separators=(",", ":")).encode("utf-8")
        marker = f"<!-- weightforge-empirical:{hashlib.sha256(identity).hexdigest()} -->"
        if any(marker in body for body in bodies):
            continue
        title = f"Empirical regression: {row['test']} / {row['metric']}"
        title = " ".join(title.split()).replace("@", "＠")[:240]
        body = (
            f"{marker}\n\nA T2 measurement left its declared inclusive band. This does not block merges.\n\n"
            "| Test | Metric | Observed | Lower | Upper |\n|---|---|---|---|---|\n"
            f"| {cell(row['test'])} | {cell(row['metric'])} | {row['value']} | {row['lower']} | {row['upper']} |\n\n"
            "Inspect the empirical workflow artifact for environment, seeds and measurements. "
            "Reproduce and investigate before drawing a scientific conclusion.\n"
        )
        if run_url is not None:
            body += f"\n[Workflow run and evidence]({run_url})\n"
        client.create(title, body)
        bodies.append(body)
        created += 1
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    rows = load_regressions(args.manifest)
    if not args.publish:
        print(f"Dry run: {len(rows)} regression records; no issues written.")
        return
    if not rows:
        print("No empirical regressions to publish.")
        return
    client = GitHubIssues(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    run_url = (
        f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}" if run_id.isdecimal() else None
    )
    print(f"Created {publish(rows, client, run_url)} regression issues.")


if __name__ == "__main__":
    main()
