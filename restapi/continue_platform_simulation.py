"""Send a one-shot ContinueSimulation request to the Java platform."""

from __future__ import annotations

import argparse
import json
from urllib import error, request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Continue Java platform simulation.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8084")
    parser.add_argument("--scenario-id", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = args.base_url.rstrip("/") + f"/Simulation/ContinueSimulation/{args.scenario_id}"
    platform_request = request.Request(
        url,
        headers={"Accept": "application/json"},
        method="PUT",
    )
    try:
        with request.urlopen(platform_request, timeout=args.timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            print(json.dumps({"status": response.status, "body": body}, ensure_ascii=False, indent=2))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"PUT {url} failed: HTTP {exc.code} {body}") from exc
    except error.URLError as exc:
        raise SystemExit(f"PUT {url} failed: {exc.reason}") from exc


if __name__ == "__main__":
    main()
