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
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib import error, request


HOST = "127.0.0.1"
PORT = 8008
PLATFORM_BASE_URL = "http://127.0.0.1:8084"
DEFAULT_AGENT_COUNT = 4
DEFAULT_POSITION = {"x": 2500.0, "y": 2500.0, "z": 200.0}

# TODO(platform-bridge): Replace the fixed target positions with MADDPG actor output.
# TODO(platform-bridge): Rename env-feedback to platform-feedback after the Java DTO/path is migrated.
# TODO(platform-bridge): Expand platform initialization from scenarioId-only to full scenario JSON generation.


@dataclass
class ServerState:
    feedback_count: int = 0
    last_feedback: dict[str, Any] | None = None
    action_count: int = 0
    last_action_response: dict[str, Any] | None = None
    auto_continue_simulation: bool = False
    continue_count: int = 0
    last_continue_action_count: int = 0
    continue_status: str = "disabled"
    continue_detail: str | None = None
    continue_base_url: str = PLATFORM_BASE_URL
    continue_scenario_id: int | None = None
    continue_timeout: float = 10.0
    platform_init_status: str = "not-requested"
    platform_init_detail: str | None = None
    platform_init_count: int = 0
    scenario_id: int | None = None
    started_at: float = field(default_factory=time.time)
    condition: threading.Condition = field(default_factory=threading.Condition)


STATE = ServerState()
BACKGROUND_SERVER: ThreadingHTTPServer | None = None
BACKGROUND_THREAD: threading.Thread | None = None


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


def list_value(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value
    return [value]


def numeric_list(value: Any) -> list[float]:
    return [float(item) for item in list_value(value)]


def extract_obs_n(payload: dict[str, Any], uav_states: list[dict[str, Any]]) -> list[list[float]]:
    raw_obs = payload.get("obs_n") or payload.get("observations")
    if isinstance(raw_obs, list) and raw_obs:
        obs_n = []
        for item in raw_obs:
            obs_n.append(numeric_list(item))
        return obs_n

    return [
        [
            state["position"]["x"],
            state["position"]["y"],
            state["position"]["z"],
        ]
        for state in uav_states
    ]


def extract_reward_n(payload: dict[str, Any], agent_count: int) -> list[float]:
    reward_n = payload.get("reward_n")
    if isinstance(reward_n, list):
        return [float(item) for item in reward_n]

    reward = extract_reward(payload)
    if isinstance(reward, list):
        return [float(item) for item in reward]
    if reward is None:
        reward = 0.0
    return [float(reward)] * agent_count


def extract_done_n(payload: dict[str, Any], agent_count: int) -> list[bool]:
    done_n = payload.get("done_n")
    if isinstance(done_n, list):
        return [bool(item) for item in done_n]
    done = bool(payload.get("done", False))
    return [done] * agent_count


def extract_info_n(payload: dict[str, Any]) -> Any:
    if "info_n" in payload:
        return payload["info_n"]
    if "info" in payload:
        return payload["info"]
    return {"n": []}


def normalize_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    uav_states = extract_uav_states(payload)
    obs_n = extract_obs_n(payload, uav_states)
    agent_count = len(obs_n) or len(uav_states) or DEFAULT_AGENT_COUNT
    return {
        "receivedAt": time.time(),
        "episodeId": payload.get("episodeId"),
        "stepIndex": payload.get("stepIndex"),
        "timeSlot": payload.get("timeSlot"),
        "uavStates": uav_states,
        "obs_n": obs_n,
        "reward": extract_reward(payload),
        "reward_n": extract_reward_n(payload, agent_count),
        "done_n": extract_done_n(payload, agent_count),
        "info_n": extract_info_n(payload),
        "raw": payload,
    }


def get_latest_feedback() -> tuple[int, dict[str, Any] | None]:
    with STATE.condition:
        return STATE.feedback_count, STATE.last_feedback


def wait_for_feedback_after(
    feedback_count: int,
    timeout: float | None = None,
) -> tuple[int, dict[str, Any]]:
    deadline = None if timeout is None else time.time() + timeout
    with STATE.condition:
        while STATE.feedback_count <= feedback_count:
            remaining = None if deadline is None else deadline - time.time()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("timed out waiting for platform feedback")
            STATE.condition.wait(timeout=remaining)

        if STATE.last_feedback is None:
            raise TimeoutError("platform feedback is empty")
        return STATE.feedback_count, STATE.last_feedback


def direction_delta(action: Any, step_size: float) -> list[float]:
    values = numeric_list(action)
    if not values:
        return [0.0, 0.0, 0.0]

    action_idx = max(range(len(values)), key=lambda idx: values[idx])
    mapping = {
        0: (0.0, 0.0, 0.0),
        1: (step_size, 0.0, 0.0),
        2: (-step_size, 0.0, 0.0),
        3: (0.0, step_size, 0.0),
        4: (0.0, -step_size, 0.0),
        5: (0.0, 0.0, step_size),
        6: (0.0, 0.0, -step_size),
    }
    return list(mapping.get(action_idx, (0.0, 0.0, 0.0)))


def clamp_position(position: list[float]) -> dict[str, float]:
    return {
        "x": min(max(float(position[0]), 0.0), 6000.0),
        "y": min(max(float(position[1]), 0.0), 6000.0),
        "z": min(max(float(position[2]), 100.0), 300.0),
    }


def current_positions(current_obs_n: Any | None = None) -> list[list[float]]:
    if current_obs_n is not None:
        positions = []
        for item in list_value(current_obs_n):
            values = numeric_list(item)
            if len(values) >= 3:
                positions.append(values[:3])
        if positions:
            return positions

    _, feedback = get_latest_feedback()
    if feedback:
        states = feedback.get("uavStates") or []
        positions = []
        for state in states:
            if not isinstance(state, dict):
                continue
            position = state.get("position") or {}
            positions.append(
                [
                    number(position.get("x"), DEFAULT_POSITION["x"]),
                    number(position.get("y"), DEFAULT_POSITION["y"]),
                    number(position.get("z"), DEFAULT_POSITION["z"]),
                ]
            )
        if positions:
            return positions

    return [
        [DEFAULT_POSITION["x"], DEFAULT_POSITION["y"], DEFAULT_POSITION["z"]]
        for _ in range(DEFAULT_AGENT_COUNT)
    ]


def current_agent_ids(agent_count: int) -> list[str]:
    _, feedback = get_latest_feedback()
    if feedback:
        states = feedback.get("uavStates") or []
        agent_ids = []
        for idx, state in enumerate(states):
            if isinstance(state, dict):
                agent_ids.append(str(state.get("agentId") or f"uav-{idx}"))
        if agent_ids:
            if len(agent_ids) < agent_count:
                agent_ids.extend(f"uav-{idx}" for idx in range(len(agent_ids), agent_count))
            return agent_ids[:agent_count]
    return [f"uav-{idx}" for idx in range(agent_count)]


def set_latest_actions(
    action_n: Any,
    current_obs_n: Any | None = None,
    step_size: float = 100.0,
) -> dict[str, Any]:
    actions = list_value(action_n)
    positions = current_positions(current_obs_n)
    agent_count = max(len(actions), len(positions), DEFAULT_AGENT_COUNT)
    agent_ids = current_agent_ids(agent_count)
    uav_states = []

    for idx in range(agent_count):
        action = actions[idx] if idx < len(actions) else [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        base_position = positions[idx] if idx < len(positions) else positions[-1]
        delta = direction_delta(action, step_size)
        target = clamp_position(
            [
                base_position[0] + delta[0],
                base_position[1] + delta[1],
                base_position[2] + delta[2],
            ]
        )
        uav_states.append({"agentId": agent_ids[idx], "position": target})

    response = {"uavStates": uav_states}
    with STATE.condition:
        STATE.action_count += 1
        STATE.last_action_response = response
        STATE.condition.notify_all()
    maybe_continue_simulation_async("action ready")
    return response


def latest_action_response() -> dict[str, Any]:
    with STATE.condition:
        if STATE.last_action_response is not None:
            return STATE.last_action_response
    return {"uavStates": default_uav_states()}


def configure_continue_simulation(
    base_url: str = PLATFORM_BASE_URL,
    scenario_id: int | None = None,
    timeout: float = 10.0,
    enabled: bool = False,
) -> None:
    with STATE.condition:
        STATE.continue_base_url = base_url
        STATE.continue_scenario_id = scenario_id
        STATE.continue_timeout = timeout
        STATE.auto_continue_simulation = enabled
        STATE.continue_status = "enabled" if enabled else "disabled"
        STATE.continue_detail = None
        STATE.scenario_id = scenario_id


def continue_simulation_once(reason: str = "manual") -> None:
    with STATE.condition:
        base_url = STATE.continue_base_url
        scenario_id = STATE.continue_scenario_id
        timeout = STATE.continue_timeout

    if scenario_id is None:
        with STATE.condition:
            STATE.continue_status = "skipped"
            STATE.continue_detail = "scenario id is not configured"
        return

    url = platform_url(base_url, f"/Simulation/ContinueSimulation/{scenario_id}")
    try:
        status, _ = send_platform_request("PUT", url, None, timeout)
        if status not in (HTTPStatus.OK, HTTPStatus.NO_CONTENT):
            raise RuntimeError(f"unexpected continue status: HTTP {status}")
        with STATE.condition:
            STATE.continue_count += 1
            STATE.continue_status = "completed"
            STATE.continue_detail = f"{reason}: continued scenario {scenario_id}"
        print(f"[platform-continue] continued scenario {scenario_id}")
    except Exception as exc:
        with STATE.condition:
            STATE.continue_status = "failed"
            STATE.continue_detail = str(exc)
        print(f"[platform-continue] failed: {exc}")


def init_simulation_once(reason: str = "manual") -> bool:
    with STATE.condition:
        base_url = STATE.continue_base_url
        scenario_id = STATE.continue_scenario_id
        timeout = STATE.continue_timeout
        STATE.platform_init_status = "running"
        STATE.platform_init_detail = f"{reason}: initializing scenario {scenario_id}"
        STATE.last_action_response = None
        STATE.condition.notify_all()

    if scenario_id is None:
        with STATE.condition:
            STATE.platform_init_status = "skipped"
            STATE.platform_init_detail = "scenario id is not configured"
        return False

    url = platform_url(base_url, f"/Simulation/InitSimulation/{scenario_id}")
    try:
        status, _ = send_platform_request("PUT", url, None, timeout)
        if status not in (HTTPStatus.OK, HTTPStatus.NO_CONTENT):
            raise RuntimeError(f"unexpected init status: HTTP {status}")
        with STATE.condition:
            STATE.platform_init_count += 1
            STATE.platform_init_status = "completed"
            STATE.platform_init_detail = f"{reason}: initialized scenario {scenario_id}"
            STATE.scenario_id = scenario_id
            STATE.condition.notify_all()
        print(f"[platform-init] initialized scenario {scenario_id}")
        return True
    except Exception as exc:
        with STATE.condition:
            STATE.platform_init_status = "failed"
            STATE.platform_init_detail = str(exc)
            STATE.condition.notify_all()
        print(f"[platform-init] failed: {exc}")
        return False


def maybe_continue_simulation_async(reason: str) -> None:
    with STATE.condition:
        enabled = STATE.auto_continue_simulation
        has_action = STATE.last_action_response is not None
        action_count = STATE.action_count
        already_continued = STATE.last_continue_action_count >= STATE.action_count
        if enabled and has_action and not already_continued:
            STATE.last_continue_action_count = STATE.action_count
    if not enabled or not has_action or already_continued:
        return
    threading.Thread(
        target=continue_simulation_once,
        args=(f"{reason} #{action_count}",),
        daemon=True,
    ).start()


def health() -> dict[str, Any]:
    return {
        "status": "running",
        "service": "maddpg-platform-rest-api",
        "uptimeSeconds": round(time.time() - STATE.started_at, 3),
        "feedbackCount": STATE.feedback_count,
        "actionCount": STATE.action_count,
        "hasAction": STATE.last_action_response is not None,
        "hasFeedback": STATE.last_feedback is not None,
        "continueSimulation": {
            "enabled": STATE.auto_continue_simulation,
            "count": STATE.continue_count,
            "lastActionCount": STATE.last_continue_action_count,
            "status": STATE.continue_status,
            "detail": STATE.continue_detail,
            "baseUrl": STATE.continue_base_url,
            "scenarioId": STATE.continue_scenario_id,
        },
        "platformInit": {
            "status": STATE.platform_init_status,
            "detail": STATE.platform_init_detail,
            "count": STATE.platform_init_count,
            "scenarioId": STATE.scenario_id,
        },
    }


def load_json_file(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("scenario JSON must be a JSON object")
    return payload


def platform_url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def send_platform_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout: float,
) -> tuple[int, dict[str, Any] | None]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    platform_request = request.Request(url, data=data, headers=headers, method=method)
    try:
        with request.urlopen(platform_request, timeout=timeout) as response:
            raw_body = response.read()
            if not raw_body:
                return response.status, None
            text_body = raw_body.decode("utf-8")
            try:
                return response.status, json.loads(text_body)
            except json.JSONDecodeError:
                return response.status, {"raw": text_body}
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed: HTTP {exc.code} {body}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"{method} {url} failed: {exc.reason}") from exc


def extract_scenario_id(response_body: dict[str, Any] | None, fallback: int | None) -> int:
    if fallback is not None:
        return fallback
    if not response_body:
        raise ValueError("platform did not return a scenario id")

    candidates: list[Any] = [response_body]
    data = response_body.get("data")
    if isinstance(data, dict):
        candidates.append(data)
    elif isinstance(data, list):
        candidates.extend(item for item in data if isinstance(item, dict))

    for item in candidates:
        scenario_id = item.get("scenarioId") or item.get("scenario_id")
        if scenario_id is not None:
            return int(scenario_id)

    raise ValueError("platform response does not contain scenarioId")


def create_platform_scenario(args: argparse.Namespace) -> int:
    payload = load_json_file(args.scenario_json)
    url = platform_url(args.platform_base_url, "/aerial-scenarios")
    if args.dry_run_platform_init:
        print(f"[platform-init] DRY RUN POST {url}")
        return extract_scenario_id(None, payload.get("scenarioId"))

    status, body = send_platform_request("POST", url, payload, args.platform_timeout)
    if status not in (HTTPStatus.OK, HTTPStatus.CREATED):
        raise RuntimeError(f"unexpected scenario creation status: HTTP {status}")
    return extract_scenario_id(body, payload.get("scenarioId"))


def init_platform_simulation(args: argparse.Namespace, scenario_id: int) -> None:
    url = platform_url(args.platform_base_url, f"/Simulation/InitSimulation/{scenario_id}")
    if args.dry_run_platform_init:
        print(f"[platform-init] DRY RUN PUT {url}")
        return

    status, _ = send_platform_request("PUT", url, None, args.platform_timeout)
    if status not in (HTTPStatus.OK, HTTPStatus.NO_CONTENT):
        raise RuntimeError(f"unexpected simulation init status: HTTP {status}")


def run_platform_initialization(args: argparse.Namespace) -> None:
    time.sleep(args.platform_init_delay)
    STATE.platform_init_status = "running"
    STATE.platform_init_detail = None
    try:
        scenario_id = args.scenario_id
        if args.scenario_json:
            scenario_id = create_platform_scenario(args)
        if scenario_id is None:
            STATE.platform_init_status = "skipped"
            STATE.platform_init_detail = "no scenario id or scenario json provided"
            return

        STATE.scenario_id = int(scenario_id)
        init_platform_simulation(args, STATE.scenario_id)
        STATE.platform_init_count += 1
        STATE.platform_init_status = "completed"
        STATE.platform_init_detail = "platform simulation initialized"
        print(f"[platform-init] initialized scenario {STATE.scenario_id}")
    except Exception as exc:
        STATE.platform_init_status = "failed"
        STATE.platform_init_detail = str(exc)
        print(f"[platform-init] failed: {exc}")


def start_background_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    global BACKGROUND_SERVER, BACKGROUND_THREAD
    if BACKGROUND_SERVER is not None:
        return BACKGROUND_SERVER

    server = ThreadingHTTPServer((host, port), PlatformApiHandler)
    BACKGROUND_SERVER = server
    BACKGROUND_THREAD = threading.Thread(target=server.serve_forever, daemon=True)
    BACKGROUND_THREAD.start()
    print(f"MADDPG platform REST API background server listening on http://{host}:{port}")
    return server


def stop_background_server() -> None:
    global BACKGROUND_SERVER, BACKGROUND_THREAD
    if BACKGROUND_SERVER is None:
        return
    BACKGROUND_SERVER.shutdown()
    BACKGROUND_SERVER.server_close()
    BACKGROUND_SERVER = None
    BACKGROUND_THREAD = None


class PlatformApiHandler(BaseHTTPRequestHandler):
    server_version = "MaddpgPlatformRestApi/0.2"

    def do_GET(self) -> None:
        if self.path == "/health":
            self.write_json(HTTPStatus.OK, health())
            return

        if self.path == "/api/v1/maddpg/uav-targets":
            self.write_json(HTTPStatus.OK, latest_action_response())
            return

        if self.path == "/api/v1/maddpg/latest-feedback":
            _, feedback = get_latest_feedback()
            self.write_json(HTTPStatus.OK, feedback or {})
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

        with STATE.condition:
            STATE.feedback_count += 1
            STATE.last_feedback = normalize_feedback(payload)
            STATE.condition.notify_all()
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
    parser.add_argument(
        "--platform-base-url",
        default=PLATFORM_BASE_URL,
        help="Java platform base URL, default: http://127.0.0.1:8084",
    )
    parser.add_argument(
        "--scenario-id",
        type=int,
        help="Existing platform scenario id to initialize after this REST API starts.",
    )
    parser.add_argument(
        "--scenario-json",
        help="Scenario JSON file to POST to /aerial-scenarios before simulation init.",
    )
    parser.add_argument(
        "--platform-timeout",
        type=float,
        default=10.0,
        help="Timeout in seconds for platform initialization calls, default: 10.",
    )
    parser.add_argument(
        "--platform-init-delay",
        type=float,
        default=0.5,
        help="Delay before calling platform init so this REST API is already listening.",
    )
    parser.add_argument(
        "--dry-run-platform-init",
        action="store_true",
        help="Print platform initialization calls without sending them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), PlatformApiHandler)
    print(f"MADDPG platform REST API listening on http://{args.host}:{args.port}")
    print("GET  /api/v1/maddpg/uav-targets")
    print("POST /api/v1/maddpg/env-feedback")
    print("GET  /health")
    if args.scenario_id is not None or args.scenario_json:
        print(f"[platform-init] scheduled for {args.platform_base_url}")
        threading.Thread(
            target=run_platform_initialization,
            args=(args,),
            daemon=True,
        ).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
