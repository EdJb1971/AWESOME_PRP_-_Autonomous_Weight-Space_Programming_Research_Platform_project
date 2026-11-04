"""Turn T2 measurements into a bounded, escaped table and regression manifest.

Unbanded measurements are UNASSESSED, never silently counted as passes. A band
violation is research evidence, not a failing correctness-test assertion.
"""

import argparse
import html
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_REPORT_BYTES = 2 * 1024 * 1024
MAX_REPORTS = 1000


@dataclass(frozen=True)
class Measurement:
    test: str
    metric: str
    value: Any
    band: tuple[float, float] | None

    @property
    def status(self) -> str:
        if self.band is None:
            return "UNASSESSED"
        return "PASS" if self.band[0] <= self.value <= self.band[1] else "REGRESSION"


def finite_number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular JSON report file")
    with path.open("rb") as stream:
        data = stream.read(MAX_REPORT_BYTES + 1)
    if len(data) > MAX_REPORT_BYTES:
        raise ValueError("JSON report is too large")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)


def read_report(path: Path) -> list[Measurement]:
    report = read_json(path)
    if not isinstance(report, dict) or not isinstance(report.get("test"), str) or not report["test"]:
        raise ValueError(f"Report needs a nonempty test identifier: {path.name}")
    measurements = report.get("measurements")
    bands = report.get("tolerance_band")
    if bands is None:
        bands = {}
    if (
        not isinstance(measurements, dict)
        or not measurements
        or len(measurements) > 1000
        or not isinstance(bands, dict)
    ):
        raise ValueError(f"Invalid measurements or tolerance_band in {path.name}")
    if bands.keys() - measurements.keys():
        raise ValueError(f"Band references a missing measurement in {path.name}")
    rows = []
    for metric, value in measurements.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite measurement in {path.name}")
        band = bands.get(metric)
        if band is not None:
            if (
                not isinstance(band, list)
                or len(band) != 2
                or not all(finite_number(bound) for bound in band)
                or band[0] > band[1]
                or not finite_number(value)
            ):
                raise ValueError(f"Invalid band or measured value in {path.name}")
            band = tuple(band)
        rows.append(Measurement(report["test"], metric, value, band))
    return rows


def cell(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, allow_nan=False)
    escaped = html.escape(text[:1000]).replace("\r", " ").replace("\n", " ")
    for char in "|@`[]()":
        escaped = escaped.replace(char, f"&#{ord(char)};")
    return escaped


def summarize(directory: Path) -> tuple[str, dict]:
    paths = sorted(directory.glob("*.json"))
    if not paths or len(paths) > MAX_REPORTS:
        raise ValueError(f"Expected between 1 and {MAX_REPORTS} empirical reports")
    if sum(path.stat().st_size for path in paths) > 20 * 1024 * 1024:
        raise ValueError("Empirical evidence exceeds the 20 MiB aggregate limit")
    rows = [row for path in paths for row in read_report(path)]
    if len(rows) > 10000:
        raise ValueError("Too many empirical measurements")
    identifiers = [(row.test, row.metric) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate test/metric identifiers in empirical reports")
    lines = [
        "# Empirical measurements",
        "",
        "T2 results do not gate merges. UNASSESSED means no band was declared.",
        "",
        "| Test | Measurement | Value | Inclusive band | Status |",
        "|---|---|---|---|---|",
    ]
    regressions = []
    for row in rows:
        band = f"[{row.band[0]}, {row.band[1]}]" if row.band is not None else "not declared"
        lines.append(f"| {cell(row.test)} | {cell(row.metric)} | {cell(row.value)} | {cell(band)} | {row.status} |")
        if row.status == "REGRESSION":
            regressions.append(
                {"test": row.test, "metric": row.metric, "value": row.value, "lower": row.band[0], "upper": row.band[1]}
            )
    return "\n".join(lines) + "\n", {"schema_version": 1, "regressions": regressions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports/empirical"))
    parser.add_argument("--output", type=Path, default=Path("reports/empirical-summary.md"))
    parser.add_argument("--regressions", type=Path, default=Path("reports/empirical-regressions.json"))
    parser.add_argument("--step-summary", type=Path)
    args = parser.parse_args()
    table, manifest = summarize(args.reports)
    for path, content in ((args.output, table), (args.regressions, json.dumps(manifest, indent=2) + "\n")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    if args.step_summary is not None:
        with args.step_summary.open("a", encoding="utf-8") as stream:
            stream.write(table)
    print(f"Rendered empirical table; {len(manifest['regressions'])} band violations.")


if __name__ == "__main__":
    main()
