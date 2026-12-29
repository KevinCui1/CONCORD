"""Verify redistributed source, license texts, and third-party boundaries."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENDORED = {
    "src/concord/methods/_vendor/susieinf.py": (
        "58e90e062d981d784af756b670b443a375ff4f733f3302bc7d1e0b59fc93ae82",
        "LICENSE",
    ),
    "src/concord/harness/_vendor/polyfun_ld.py": (
        "280fe9fe76184ad7c595997d9d787b368a3879eaba253d71673a4792acdc6b07",
        "LICENSES/third-party/PolyFun-MIT.txt",
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    errors: list[str] = []
    for source, (expected_hash, license_path) in VENDORED.items():
        path = ROOT / source
        license_file = ROOT / license_path
        if not path.is_file() or sha256(path) != expected_hash:
            errors.append(f"vendored source differs from recorded upstream bytes: {source}")
        if not license_file.is_file() or license_file.stat().st_size < 500:
            errors.append(f"missing or incomplete third-party license: {license_path}")

    # RSparsePro's no-derivatives license is recorded, but its source is not redistributed.
    if (ROOT / "src/concord/methods/_vendor/rsparsepro_ld.py").exists():
        errors.append("RSparsePro source must not be redistributed")

    if not (ROOT / "LICENSES/third-party/Phosphor-MIT.txt").is_file():
        errors.append("missing Phosphor icon license")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    required_terms = (
        "SuSiE-inf", "PolyFun", "RSparsePro", "Phosphor", "GPL-3.0", "MIT License", "CC BY-NC-ND 4.0"
    )
    for required in required_terms:
        if required not in notice:
            errors.append(f"NOTICE omits required attribution or license: {required}")

    if errors:
        for error in errors:
            print(f"FAIL  {error}")
        return 1
    print("PASS  third-party sources, license texts, and distribution boundaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
