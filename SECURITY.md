# Security & Data Governance Policy

## 1. Scope & Scientific Data Privacy
This repository implements an empirically calibrated two-stage econometric and agent-based modeling pipeline:
- **Public Archival Data Only:** Only anonymized, publicly distributable research data (Fisman, Iyengar, Kamenica & Simonson, 2006 Columbia Speed Dating archive) may be stored in `data/`.
- **Restricted Microdata Prohibition:** Restricted-use or registration-gated longitudinal datasets (such as UNC Add Health or ICPSR HCMST microdata) are **strictly blocked** via `.gitignore` (`*addhealth*`, `*icpsr*`, `*.dta`, `*.sav`, `*.sas7bdat`) and must never be committed to version control.
- **Zero Local Path or PII Leakage:** All exported JSON, Markdown, Excel, and PDF reports sanitize filesystem paths to portable repository-relative POSIX paths (`data/Speed Dating Data.csv`) so local machine usernames and directory structures are never exposed.
- **No Legacy OLE Macro Files:** Legacy binary `.doc` files and temporary Office lock files (`~$*`) are excluded by `.gitignore`.

## 2. Code & Supply-Chain Security Controls
- **Zero Dynamic Execution:** The codebase contains no `eval()`, `exec()`, `pickle`, or `shell=True` subprocess invocations.
- **Offline Deterministic Pipeline:** `src/data_loader.py` reads strictly from local disk and performs SHA-256 verification without runtime network calls.
- **Least-Privilege CI:** GitHub Actions workflows enforce `permissions: contents: read` and automated secret/path leak checks on every push and pull request.
- **Automated Dependency Auditing:** Dependabot monitors `pip` and `github-actions` dependencies weekly for security advisories.

## 3. Reporting a Vulnerability
If you discover a security vulnerability, accidental credential exposure, or data-governance issue in this repository, please report it privately via **GitHub Private Vulnerability Reporting** under the repository's **Security -> Advisories** tab rather than opening a public issue.
