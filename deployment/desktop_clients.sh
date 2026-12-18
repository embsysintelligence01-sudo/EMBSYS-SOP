#!/usr/bin/env bash
set -euo pipefail
SOP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$SOP_ROOT/configs/service.env" ]]; then
    set -a
    source "$SOP_ROOT/configs/service.env"
    set +a
fi
hardware="$("$SOP_ROOT/runtime/environments/controller/bin/python" - <<'PY'
import json
import os
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

token = os.environ.get("EMBSYS_API_TOKEN")
headers = {"Authorization": "Bearer " + token} if token else {}
request = Request("http://127.0.0.1:8765/api/hardware", headers=headers)
requested_start = False
for _ in range(40):
    try:
        with urlopen(request, timeout=1) as response:
            print(json.load(response)["hardware"])
            break
    except HTTPError as exc:
        if exc.code == 401:
            print("browser-only")
            break
        time.sleep(.25)
    except OSError:
        if not requested_start:
            subprocess.run(["systemctl", "--user", "start", "embsys-sop.service"], check=True)
            requested_start = True
        time.sleep(.25)
else:
    raise SystemExit("Controller did not become available")
PY
)"
xdg-open http://127.0.0.1:8765/ >/dev/null 2>&1 &
if [[ "$hardware" == virtual ]]; then
    exec "$SOP_ROOT/runtime/environments/purity/bin/python" "$SOP_ROOT/ui/virtual_panel.py"
fi
