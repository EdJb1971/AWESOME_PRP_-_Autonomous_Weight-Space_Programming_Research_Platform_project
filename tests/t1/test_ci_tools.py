"""CI helpers must fail on stale contracts and malformed evidence, without network."""

import json
import re
from pathlib import Path

import pytest
import yaml

from scripts.check_contracts import check_openapi
from scripts.empirical_summary import MAX_REPORT_BYTES, read_report, summarize
from scripts.report_regressions import GitHubIssues, load_regressions, publish


def report_file(tmp_path, *, value=3, band=None, test="toy", metric="score"):
    path = tmp_path / "measurement.json"
    path.write_text(
        json.dumps(
            {
                "test": test,
                "measurements": {metric: value},
                "tolerance_band": {metric: band} if band is not None else None,
            }
        )
    )
    return path


def test_contract_check_rejects_missing_and_stale_spec_without_rewriting(tmp_path):
    path = tmp_path / "openapi.json"
    schema = {"openapi": "3.1.0", "paths": {}}
    with pytest.raises(ValueError, match="Stale"):
        check_openapi(path, schema)
    stale = '{"old":true}\n'
    path.write_text(stale)
    with pytest.raises(ValueError, match="Stale"):
        check_openapi(path, schema)
    assert path.read_text() == stale
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
    check_openapi(path, schema)


@pytest.mark.parametrize(
    "value,band,status",
    [
        (3, [1, 3], "PASS"),
        (1, [1, 3], "PASS"),
        (0, [1, 3], "REGRESSION"),
        (4, [1, 3], "REGRESSION"),
        (3, None, "UNASSESSED"),
    ],
)
def test_empirical_decisions_use_inclusive_declared_bands(tmp_path, value, band, status):
    report_file(tmp_path, value=value, band=band)
    table, manifest = summarize(tmp_path)
    assert f"| {status} |" in table
    assert len(manifest["regressions"]) == (status == "REGRESSION")
    if status == "REGRESSION":
        assert manifest["regressions"][0] == {"test": "toy", "metric": "score", "value": value, "lower": 1, "upper": 3}


@pytest.mark.parametrize(
    "value,band",
    [
        (True, [0, 1]),
        ("3", [0, 4]),
        (3, [4, 0]),
        (3, [False, 4]),
        (3, [0]),
        (3, [0, 1, 4]),
        (float("nan"), [0, 4]),
        (3, [0, float("inf")]),
        (3, [0, 10**1000]),
    ],
)
def test_bad_values_or_bands_are_not_published_as_valid_evidence(tmp_path, value, band):
    path = report_file(tmp_path, value=value, band=band)
    with pytest.raises(ValueError):
        read_report(path)


@pytest.mark.parametrize(
    "raw",
    [
        '{"test":"a","test":"b","measurements":{"x":1}}',
        '{"test":"a","measurements":{"x":1},"tolerance_band":{"missing":[0,1]}}',
        '{"test":"a","measurements":{"x":1},"tolerance_band":[]}',
        '{"test":"a","measurements":{}}',
        "[]",
        "not json",
    ],
)
def test_malformed_report_schema_is_rejected(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    with pytest.raises(ValueError):
        read_report(path)


def test_missing_duplicate_oversize_and_non_file_evidence_are_errors(tmp_path):
    with pytest.raises(ValueError, match="Expected between"):
        summarize(tmp_path)
    path = report_file(tmp_path)
    (tmp_path / "duplicate.json").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(tmp_path)
    path.write_bytes(b" " * (MAX_REPORT_BYTES + 1))
    with pytest.raises(ValueError, match="too large"):
        read_report(path)
    with pytest.raises(ValueError, match="regular"):
        read_report(tmp_path)


def test_report_text_is_escaped_for_tables_and_notifications(tmp_path):
    report_file(tmp_path, value=5, band=[0, 1], test="<script>|\n@team", metric="[link](https://example.com)")
    table, manifest = summarize(tmp_path)
    assert "<script>" not in table and "@team" not in table and "[link]" not in table
    assert "&lt;script&gt;" in table and "&#124;" in table and "&#64;team" in table
    assert manifest["regressions"][0]["test"] == "<script>|\n@team"


class FakeIssues:
    def __init__(self):
        self.created = []

    def existing_bodies(self):
        return [body for _, body in self.created]

    def create(self, title, body):
        self.created.append((title, body))


def test_issue_reporting_is_deduplicated_and_preserves_measurement_identity(tmp_path):
    report_file(tmp_path, value=5, band=[0, 1])
    _, manifest = summarize(tmp_path)
    client = FakeIssues()
    assert publish(manifest["regressions"] * 2, client) == 1
    assert publish(manifest["regressions"], client) == 0
    assert "5" in client.created[0][1]
    assert "<!-- weightforge-empirical:" in client.created[0][1]
    second = {**manifest["regressions"][0], "metric": "other"}
    assert publish([second], client) == 1
    assert publish([], client) == 0


@pytest.mark.parametrize("value", [0, 1])
def test_issue_manifest_cannot_report_an_in_band_result(tmp_path, value):
    path = tmp_path / "regressions.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "regressions": [
                    {"test": "a", "metric": "b", "value": value, "lower": 0, "upper": 1},
                ],
            }
        )
    )
    with pytest.raises(ValueError):
        load_regressions(path)


def test_issue_publisher_defaults_to_dry_run(tmp_path, monkeypatch, capsys):
    from scripts import report_regressions

    report_file(tmp_path, value=5, band=[0, 1])
    _, manifest = summarize(tmp_path)
    path = tmp_path / "regressions.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr("sys.argv", ["report_regressions", str(path)])
    monkeypatch.setattr(report_regressions, "GitHubIssues", lambda *a: pytest.fail("Network client in dry run"))
    report_regressions.main()
    assert "no issues written" in capsys.readouterr().out


@pytest.mark.parametrize("repository", ["https://evil.example", "../other/repo", "a/b?token=", "a/b/else"])
def test_issue_repository_cannot_change_the_api_destination(repository):
    with pytest.raises(ValueError, match="owner/repository"):
        GitHubIssues(repository, "test-token")


def test_workflow_actions_are_pinned_and_prs_have_no_write_permissions():
    root = Path(__file__).resolve().parents[2]
    ci = yaml.load((root / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    nightly = yaml.load((root / ".github/workflows/empirical.yml").read_text(), Loader=yaml.BaseLoader)
    assert "pull_request" in ci["on"] and "pull_request_target" not in ci["on"]
    assert ci["permissions"] == {"contents": "read"}
    for job in ci["jobs"].values():
        assert "permissions" not in job
        assert job["timeout-minutes"] == "10"
    assert "pull_request" not in nightly["on"]
    assert "default_branch" in nightly["jobs"]["empirical"]["runs-on"]
    assert "default_branch" in nightly["jobs"]["report-regressions"]["if"]
    assert "permissions" not in nightly["jobs"]["empirical"]
    assert nightly["jobs"]["report-regressions"]["permissions"]["issues"] == "write"
    for path in (root / ".github").rglob("*.yml"):
        document = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        jobs = document.get("jobs", {"composite": document["runs"]} if "runs" in document else {})
        for job in jobs.values():
            for step in job.get("steps", []):
                if "uses" in step and not step["uses"].startswith("./"):
                    assert re.fullmatch(r"[\w-]+/[\w-]+@[a-f0-9]{40}", step["uses"]), step["uses"]
