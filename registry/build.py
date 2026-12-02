"""Version registry and drift check (P8-3 / B11-T3).

One machine-readable snapshot of what produced a case: engine version,
measurement method, every artifact schema, environment package versions,
model licence states and data-set states. `check_registry` fails whenever
the registry disagrees with the code that is actually running, so a stale
registry cannot be cited as evidence.

No timestamps: the registry is deterministic for a fixed environment.
Per-run binding happens through the trail, which records the engine
version inside each component.
"""

from __future__ import annotations

import argparse
import json
from importlib import metadata
from pathlib import Path

from engine import __version__ as ENGINE_VERSION
from engine.audit import METHOD, SCHEMA as AUDIT_SCHEMA
from report.structured import SCHEMA as REPORT_SCHEMA
from trail.case import SCHEMA as TRAIL_SCHEMA

SCHEMA = "nucleo.registry/1"
CHANGE_LOG = "docs/CHANGE-CONTROL.md"
MASK_SCHEMA = "nucleo.mask/1"
INGEST_MANIFEST_SCHEMA = "nucleo.ingest.manifest/1"
PHI_SCAN_SCHEMA = "nucleo.ingest.phi_scan/1"
DEPENDENCIES = ("numpy", "scipy", "pydicom", "nibabel")

MODELS = {
    "omni_lesion": {
        "licence": "Apache-2.0 code / NC weights (weights unpublished)",
        "state": "quarantined",
        "role": "optional segmentation backend",
    },
    "radar": {
        "licence": "CC BY-NC-SA 4.0 (code + weights)",
        "state": "quarantined",
        "role": "research oracle only (P7-5)",
    },
    "lingsante_3_1": {
        "licence": "MIT",
        "state": "eligible",
        "role": "optional narrative slot-filling (P7-3)",
    },
}

DATA = {
    "rider_lung_ct": {"state": "pending", "use": "B4 noise floor (N-4)"},
    "flare_2022": {"state": "pending", "use": "B1/B2 segmentation metrics (N-5)"},
    "hand_cases": {
        "state": "synthetic",
        "use": "rule arithmetic only, not an accuracy claim",
        "evidence": "docs/HAND-CASE-DIFFERENTIAL.md",
    },
}

REGULATORY_DOCS = {
    "intended_use": "docs/regulatory/INTENDED-USE.md",
    "risk_register": "docs/regulatory/RISK-REGISTER.md",
    "data_governance": "docs/regulatory/DATA-GOVERNANCE.md",
    "licences": "docs/LICENCES.md",
    "predicate_strategy": "docs/regulatory/PREDICATE-STRATEGY.md",
    "methods": "docs/METHODS.md",
}


class RegistryError(ValueError):
    """The registry does not match the running code."""


def _installed(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def build_registry() -> dict:
    return {
        "schema": SCHEMA,
        "engine_version": ENGINE_VERSION,
        "method": dict(METHOD),
        "schemas": {
            "ingest_manifest": INGEST_MANIFEST_SCHEMA,
            "phi_scan": PHI_SCAN_SCHEMA,
            "mask": MASK_SCHEMA,
            "audit": AUDIT_SCHEMA,
            "report": REPORT_SCHEMA,
            "trail": TRAIL_SCHEMA,
        },
        "dependencies": {name: _installed(name) for name in DEPENDENCIES},
        "models": {name: dict(entry) for name, entry in MODELS.items()},
        "data": {name: dict(entry) for name, entry in DATA.items()},
        "regulatory": dict(REGULATORY_DOCS),
        "change_log": CHANGE_LOG,
    }


def check_registry(registry: dict) -> None:
    """Raise RegistryError on any drift from the running code."""
    if not isinstance(registry, dict):
        raise RegistryError("registry must be an object")
    errors: list[str] = []
    if registry.get("schema") != SCHEMA:
        errors.append(f"schema {registry.get('schema')!r}, expected {SCHEMA!r}")
    if registry.get("engine_version") != ENGINE_VERSION:
        errors.append(
            f"engine_version {registry.get('engine_version')!r} != running {ENGINE_VERSION!r}"
        )
    method = registry.get("method") or {}
    if method.get("version") != ENGINE_VERSION:
        errors.append("method.version does not equal the engine version")
    if method.get("function") != METHOD["function"]:
        errors.append(f"method.function {method.get('function')!r} != {METHOD['function']!r}")

    schemas = registry.get("schemas") or {}
    expected = {
        "audit": AUDIT_SCHEMA,
        "report": REPORT_SCHEMA,
        "trail": TRAIL_SCHEMA,
    }
    for key, value in expected.items():
        if schemas.get(key) != value:
            errors.append(f"schemas.{key} {schemas.get(key)!r} != {value!r}")

    models = registry.get("models") or {}
    for name in MODELS:
        if models.get(name, {}).get("state") != MODELS[name]["state"]:
            errors.append(f"models.{name} state missing or changed")
    for name in ("omni_lesion", "radar"):
        if models.get(name, {}).get("state") != "quarantined":
            errors.append(f"models.{name} must stay quarantined until the licence test changes")

    data = registry.get("data") or {}
    for name in DATA:
        if name not in data:
            errors.append(f"data.{name} missing")

    change_log = registry.get("change_log")
    if change_log != CHANGE_LOG:
        errors.append(f"change_log {change_log!r} != {CHANGE_LOG!r}")
    elif not (Path(__file__).resolve().parents[1] / CHANGE_LOG).exists():
        errors.append(f"change log file {CHANGE_LOG!r} is missing")

    regulatory = registry.get("regulatory") or {}
    for key, expected_path in REGULATORY_DOCS.items():
        if regulatory.get(key) != expected_path:
            errors.append(f"regulatory.{key} {regulatory.get(key)!r} != {expected_path!r}")
        elif not (Path(__file__).resolve().parents[1] / expected_path).exists():
            errors.append(f"regulatory document {expected_path!r} is missing")

    if errors:
        raise RegistryError("; ".join(errors))


def write_registry(registry: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="registry.build",
        description="Write or verify the version registry",
    )
    parser.add_argument("--out", type=Path, help="registry JSON to write")
    parser.add_argument("--verify", type=Path, help="verify an existing registry")
    args = parser.parse_args(argv)

    if args.verify:
        try:
            registry = json.loads(args.verify.read_text(encoding="utf-8"))
            check_registry(registry)
        except (OSError, json.JSONDecodeError, RegistryError) as exc:
            print(f"registry invalid: {exc}")
            return 1
        print(json.dumps(
            {"verified": str(args.verify), "engine_version": registry["engine_version"]},
            indent=2,
        ))
        return 0

    if args.out is None:
        print("error: pass --out or --verify")
        return 1
    registry = build_registry()
    write_registry(registry, args.out)
    print(json.dumps(
        {
            "out": str(args.out),
            "engine_version": registry["engine_version"],
            "schemas": registry["schemas"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
