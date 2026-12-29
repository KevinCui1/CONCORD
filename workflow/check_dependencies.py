"""Run pip-audit and flag new findings or fixes for the two reviewed advisories."""

import json
import subprocess
import sys

# See docs/methods.md for the affected operations and the study's use of these packages.
REVIEWED = {("lightgbm", "4.6.0", "CVE-2026-92786"), ("pillow", "13.0.0", "CVE-2026-137940")}


def main() -> int:
    scan = subprocess.run(
        [sys.executable, "-m", "pip_audit", "--local", "--skip-editable", "--format=json"],
        stdout=subprocess.PIPE, text=True,
    )
    if scan.returncode not in (0, 1):
        return scan.returncode
    findings = 0
    failed = False
    for dep in json.loads(scan.stdout)["dependencies"]:
        if dep.get("skip_reason") and dep["name"] != "concord-finemap":
            print("Unscanned dependency", dep["name"], dep["skip_reason"])
            failed = True
        for issue in dep.get("vulns", []):
            findings += 1
            key = (dep["name"].lower(), dep["version"], issue["id"])
            fixes = issue["fix_versions"]
            reviewed = key in REVIEWED and not fixes
            level = "warning" if reviewed else "error"
            print(f"::{level}::{key} | fixes {fixes or 'none listed'}")
            failed |= not reviewed
    return int(failed or (scan.returncode and not findings))


if __name__ == "__main__":
    raise SystemExit(main())
