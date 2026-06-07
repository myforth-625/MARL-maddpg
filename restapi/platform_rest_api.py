"""
Minimal REST bridge for Java platform integration.

Endpoint 1:
    GET /api/v1/maddpg/uav-targets
    Python returns only UAV target positions.

Endpoint 2:
    POST /api/v1/maddpg/env-feedback
    Java sends updated UAV positions and reward. Python returns HTTP 200 OK
    with an empty body.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


HOST = "127.0.0.1"
PORT = 8008
DEFAULT_AGENT_COUNT = 4
DEFAULT_POSITION = {"x": 2500.0, "y": 2500.0, "z": 200.0}


@dataclass
class ServerState:
    feedback_count: int = 0
    last_feedback: dict[str, Any] | None = None
    started_at: float = field(default_factory=time.time)


STATE = ServerState()


def default_uav_states() -> list[dict[str, Any]]:
    return [
        {
            "agentId": f"uav-{idx}",
            "position": dict(DEFAULT_POSITION),
        }
        for idx in range(DEFAULT_AGENT_COUNT)
    ]


def number(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def read_position(item: dict[str, Any]) -> dict[str, float]:
    position = item.get("position", item)
    return {
        "x": number(position.get("x"), DEFAULT_POSITION["x"]),
        "y": number(position.get("y"), DEFAULT_POSITION["y"]),
        "z": number(position.get("z"), DEFAULT_POSITION["z"]),
    }


def extract_uav_states(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_states = payload.get("uavStates") or []
    if not isinstance(raw_states, list):
        return []

    states = []
    for idx, item in enumerate(raw_states):
        if not isinstance(item, dict):
            continue
        states.append(
            {
                "agentId": str(item.get("agentId") or f"uav-{idx}"),
                "position": read_position(item),
            }
        )
    return states


def extract_reward(payload: dict[str, Any]) -> Any:
    if "reward" in payload:
        return payload["reward"]
    if "rewardValue" in payload:
        return payload["rewardValue"]
    if "reward_n" in payload:
        return payload["reward_n"]
    return None


def health() -> dict[str, Any]:
    return {
        "status": "running",
        "service": "maddpg-platform-rest-api",
        "uptimeSeconds": round(time.time() - STATE.started_at, 3),
        "feedbackCount": STATE.feedback_count,
    }


class PlatformApiHandler(BaseHTTPRequestHandler):
    server_version = "MaddpgPlatformRestApi/0.2"

    def do_GET(self) -> None:
        if self.path == "/health":
            self.write_json(HTTPStatus.OK, health())
            return

        if self.path == "/api/v1/maddpg/uav-targets":
            self.write_json(HTTPStatus.OK, {"uavStates": default_uav_states()})
            return

        self.write_json(
            HTTPStatus.NOT_FOUND,
            {"message": f"unknown endpoint: {self.path}"},
        )

    def do_POST(self) -> None:
        if self.path != "/api/v1/maddpg/env-feedback":
            self.write_json(
                HTTPStatus.NOT_FOUND,
                {"message": f"unknown endpoint: {self.path}"},
            )
            return

        try:
            payload = self.read_json_body()
        except ValueError:
            self.send_status_only(HTTPStatus.BAD_REQUEST)
            return

        STATE.feedback_count += 1
        STATE.last_feedback = {
            "receivedAt": time.time(),
            "uavStates": extract_uav_states(payload),
            "reward": extract_reward(payload),
        }
        self.send_status_only(HTTPStatus.OK)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_cors_headers()
        self.end_headers()

    def read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}
        raw_body = self.rfile.read(content_length).decode("utf-8")
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def write_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_status_only(self, status: HTTPStatus) -> None:
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {self.address_string()} {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MADDPG platform REST API.")
    parser.add_argument("--host", default=HOST, help="Host to bind, default: 127.0.0.1")
    parser.add_argument("--port", type=int, default=PORT, help="Port to bind, default: 8008")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), PlatformApiHandler)
    print(f"MADDPG platform REST API listening on http://{args.host}:{args.port}")
    print("GET  /api/v1/maddpg/uav-targets")
    print("POST /api/v1/maddpg/env-feedback")
    print("GET  /health")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
