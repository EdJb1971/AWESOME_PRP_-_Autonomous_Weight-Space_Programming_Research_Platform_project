# Continuous integration

The implementation is published on `slice-0.5-ci` and verified both locally and on GitHub. [Correctness run](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722245) completed successfully in about 2m26s: Windows 239 T1 passed; Linux 235 passed with 4 platform skips; browser, tooling, build, contracts and audits green. [Empirical preview](https://github.com/EdJb1971/AWESOME_PRP_-_Autonomous_Weight-Space_Programming_Research_Platform_project/actions/runs/41788722385) completed in about 1m29s, and its table artifact was downloaded and inspected. These are observed run times, not a guarantee about queueing or future dependency downloads. `main` remains unchanged; merging the branch activates the default-branch schedule. No PR or live regression issue was created during verification.

## Correctness checks

`.github/workflows/ci.yml` runs on pushes, pull requests and manual dispatch. All jobs have ten-minute timeouts and run independently:

| Check | What it proves |
|---|---|
| Backend (Ubuntu and Windows) | Full backend/test/maintenance-script Ruff and formatting checks, strict core mypy, offline deterministic T1 tests; JUnit artifacts retained |
| Contracts, workbench and browser tests | Clean `npm ci`, generator dependency compatibility, OpenAPI and TypeScript drift, strict typecheck and production build, real-API Chromium tests; traces and screenshots retained |
| Dependency audits | All pinned Python dependencies scanned with `pip-audit`, including the Linux-only uvloop pin; all npm dependencies scanned, including development tooling; JSON reports retained |

Python jobs create the repository `.venv` with CPython 3.14. Only the Torch CPU wheel is fetched from its dedicated index using `--no-deps`; the following constrained editable install resolves all its dependencies from PyPI. This avoids both CUDA downloads and trying to find unrelated pinned packages on the CPU wheel index. `requirements.lock` pins the development environment; Linux-only requirements use markers. The workflow runs `pip check` after installation.

Actions are pinned to commit SHAs. PR jobs use hosted runners with `contents: read`, do not persist checkout credentials, and never receive issue-writing credentials. No `pull_request_target` workflow is used. Configure branch protection to require these checks after the first hosted run; branch protection is a repository setting, not something a committed YAML file enforces.

The drift command is read-only: it compares the spec with `weightforge openapi`'s canonical output and runs the generator's `--check` mode. To repair drift, regenerate both files and review the diff:

```powershell
.venv\Scripts\python -m scripts.check_contracts
.venv\Scripts\weightforge openapi
npm --prefix frontend run gen:api
```

## Generator dependency patch

`openapi-typescript` 7.13.0 depends on Redocly 1.x. Forcing Redocly 2.x breaks its internal imports/configuration API. The compatible dependency tree therefore pins Redocly 1.34.23, overrides its vulnerable minimatch dependency to 11.0.1, and applies a one-line patch adapting the CommonJS call to minimatch's named export. The patch is checked in under `frontend/patches/` and applied by `patch-package --error-on-fail` during `npm ci`; failure to apply it fails installation.

`npm run test:tooling` exercises the real Redocly URL/header-matching caller with matching and non-matching origins, without making network calls. Contract checking verifies that generated types stay unchanged. Both audits are currently clean, without advisory suppressions. Revisit the patch when the generator supports a patched Redocly release natively. Do not use `npm audit fix --force` to downgrade the generator blindly. [Upstream advisory](https://github.com/advisories/GHSA-g3hv-75wg-m249).

## Empirical workflow

`.github/workflows/empirical.yml` runs daily at 15:23 UTC after merging to the default branch and supports manual dispatch. It also previews pushes that change its workflow, backend setup, reporting tools, T2 tests or dependency lock. It is separate from required PR correctness checks. Today its only T2 demonstration measures a locally constructed tiny model's CPU latency. Its broad 0–1000 ms median/p90 bands are operational ceilings; they do not establish any pretrained-model capability. Thread count is recorded without a band and appears as **UNASSESSED**.

The default runner is hosted Ubuntu. To use a trusted Linux research/GPU runner with pre-cached models, set repository variable `WEIGHTFORGE_EMPIRICAL_RUNNER` to a JSON runner-label list such as `["self-hosted","linux","weightforge-empirical"]`. Only default-branch runs may select that runner or restore model-cache files under `HF_HOME`. Feature-branch previews always use hosted Ubuntu, with no issue-writing job. Hugging Face remains offline during tests. No pretrained models are downloaded by the current demonstration. Future T2 slices must provide their models, datasets and bands.

After each run:

1. T2 measurements record seeds, environment, source commit and working-tree status.
2. `scripts.empirical_summary` validates JSON evidence and renders a table into the Actions job summary and a Markdown artifact. Bands are inclusive; missing bands are unassessed. Missing evidence, malformed values, duplicate identifiers and invalid bands fail reporting rather than appearing green.
3. Artifacts preserve the source reports, table, regression manifest and JUnit result, including on test failures.
4. On the default branch, a separate hosted job receives `issues: write` only after successful execution/reporting. It creates one open issue per test/metric that left its band, links the workflow run, and deduplicates repeated reports. This job was correctly skipped in the verified feature-branch preview. Band violations do not fail T1 or gate merges. Execution/reporting failures remain visible failed workflow runs.

The issue reporter defaults to dry run. Local verification never creates issues:

```powershell
.venv\Scripts\python -m pytest -m empirical
.venv\Scripts\python -m scripts.empirical_summary
.venv\Scripts\python -m scripts.report_regressions reports/empirical-regressions.json
```

Reports and artifacts stay out of git. The table is at `reports/empirical-summary.md`; inspect the source JSON before interpreting a scientific result. [GitHub's workflow security guidance](https://docs.github.com/en/actions/reference/security/secure-use) explains the permission and runner boundaries used here.
