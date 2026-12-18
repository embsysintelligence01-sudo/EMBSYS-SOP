#!/usr/bin/env python3
"""Import engines from a clean tracked checkout with explicitly provisioned assets."""

import json, os, shutil, subprocess, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import interpreter, engine_environment


def main():
    checkout = ROOT / "runtime/validation" / ("clean-checkout-" + uuid.uuid4().hex[:8])
    subprocess.run(
        [
            "git",
            "clone",
            "--quiet",
            "--no-hardlinks",
            "--single-branch",
            str(ROOT),
            str(checkout),
        ],
        check=True,
    )
    (checkout / "models").symlink_to(ROOT / "models", target_is_directory=True)
    (checkout / "runtime").mkdir(exist_ok=True)
    for name in ("environments", "model-cache"):
        (checkout / "runtime" / name).symlink_to(
            ROOT / "runtime" / name, target_is_directory=True
        )
    if (ROOT / "configs/local.toml").exists():
        shutil.copy2(ROOT / "configs/local.toml", checkout / "configs/local.toml")
    evidence_code = """import importlib,inspect,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve()
for name in ('archive','compact','historical_cleanup','live_retention','purity_report','recording','simple_session','surveillance','verification'):
 module=importlib.import_module('shared.evidence.'+name)
 assert pathlib.Path(inspect.getfile(module)).resolve().is_relative_to(root),name
import jewel_tracker_5,packet_app
print('Purity, sealing and nine evidence modules imported from clean tracked source')
"""
    results = []
    for family, code, paths in [
        (
            "purity",
            evidence_code,
            [
                checkout / "engines/Jeweltracker",
                checkout / "engines/Packetsealing_001",
                checkout,
            ],
        ),
        (
            "releasing",
            'import packet_cut.desktop.worker; import packet_cut.desktop.ocr; print("Release worker and OCR imports passed")',
            [checkout / "engines/PacketReleasing/automated_app", checkout],
        ),
        (
            "controller",
            'import core.controller,backend.api,services.jobs,services.reporting,services.report_export; print("Controller/publication imports passed")',
            [checkout],
        ),
    ]:
        python = (
            ROOT / "runtime/environments/controller/bin/python"
            if family == "controller"
            else interpreter(family)
        )
        env = (
            os.environ.copy() if family == "controller" else engine_environment(family)
        )
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, paths)),
            QT_QPA_PLATFORM="offscreen",
            JEWEL_TRACKER_DIR=str(checkout / "engines/Jeweltracker"),
            JEWEL_PACKET_DIR=str(checkout / "engines/Packetsealing_001"),
        )
        result = subprocess.run(
            [str(python), "-c", code, str(checkout)],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        results.append(
            dict(
                component=family,
                passed=result.returncode == 0,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        )
    output = ROOT / "outputs/phase2/clean-checkout.json"
    output.write_text(
        json.dumps(dict(checkout=str(checkout), results=results), indent=2) + "\n"
    )
    print(output)
    for row in results:
        print(row["component"], row["passed"], row["stdout"], row["stderr"][-1200:])
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
