"""MCP stdio server. Tools call ExperimentService; they do not run a shell."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from t2i_interp.agent.errors import AgentError
from t2i_interp.agent.interaction import bind_interaction, redact, refs_from_result, reset_interaction
from t2i_interp.agent.service import ExperimentService
from t2i_interp.agent.store import new_id

TOOLS = [
    "list_capabilities",
    "get_workflow_schema",
    "create_study",
    "register_dataset",
    "record_hypothesis",
    "create_experiment",
    "validate_experiment",
    "run_experiment",
    "run_workflow",
    "get_run",
    "cancel_run",
    "inspect_evidence",
    "compare_conditions",
    "evaluate_hypothesis",
    "register_extension",
    "record_interpretation",
    "export_report",
    "create_interaction",
    "append_interaction_event",
    "get_interaction",
    "list_interaction_events",
    "check_report_completeness",
    "export_interaction_report",
]

_SKIP_TOOL_LOG = {
    "list_capabilities",
    "get_workflow_schema",
    "append_interaction_event",
    "get_interaction",
    "list_interaction_events",
    "check_report_completeness",
}


def dispatch(service: ExperimentService, method: str, params: dict | None) -> dict:
    params = params or {}
    if method in {"initialize", "ping"}:
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "dreamreader", "version": "0.1.0"}}
    if method == "tools/list":
        return {"tools": [{"name": name, "description": f"DreamReader {name}", "inputSchema": {"type": "object"}} for name in TOOLS]}
    if method == "tools/call":
        name = params.get("name")
        arguments = dict(params.get("arguments") or {})
        if name not in TOOLS:
            raise AgentError(f"unknown tool {name}")
        interaction_id = arguments.get("interaction_id")
        call_id = arguments.get("call_id")
        if interaction_id and not call_id:
            call_id = new_id("call")
            arguments["call_id"] = call_id
        token = bind_interaction(interaction_id, call_id)
        try:
            if interaction_id and name not in _SKIP_TOOL_LOG:
                service.append_interaction_event(
                    interaction_id,
                    {
                        "event_type": "tool_request",
                        "actor": "agent",
                        "source": "mcp",
                        "call_id": call_id,
                        "idempotency_key": f"mcp_tool_request:{call_id}",
                        "payload": {"tool": name, "call_id": call_id, "arguments": redact(arguments)},
                    },
                )
            result = getattr(service, name)(**_adapt(name, arguments))
            if interaction_id and name not in _SKIP_TOOL_LOG:
                service.append_interaction_event(
                    interaction_id,
                    {
                        "event_type": "tool_outcome",
                        "actor": "service",
                        "source": "mcp",
                        "call_id": call_id,
                        "idempotency_key": f"mcp_tool_outcome:{call_id}",
                        "payload": {"tool": name, "call_id": call_id, "refs": refs_from_result(result if isinstance(result, dict) else {})},
                    },
                )
            return {"content": [{"type": "text", "text": json.dumps(result, default=str)}], "isError": False}
        finally:
            reset_interaction(token)
    raise AgentError(f"unsupported MCP method {method}")


def _adapt(name: str, arguments: dict) -> dict:
    if name == "get_workflow_schema":
        return {"workflow": arguments["workflow"]}
    if name in {"validate_experiment"}:
        return {"experiment_id": arguments["experiment_id"]}
    if name == "run_experiment":
        return {
            "experiment_id": arguments["experiment_id"],
            "idempotency_key": arguments["idempotency_key"],
            "retry_of": arguments.get("retry_of"),
        }
    if name == "get_run":
        return {"run_id": arguments["run_id"]}
    if name == "cancel_run":
        return {"run_id": arguments["run_id"]}
    if name == "export_report":
        return {"study_id": arguments["study_id"], "formats": arguments.get("formats")}
    if name == "create_interaction":
        return {
            "study_id": arguments["study_id"],
            "host_session": arguments.get("host_session"),
            "capture_mode": arguments.get("capture_mode") or "tool_calls_only",
        }
    if name == "append_interaction_event":
        return {"interaction_id": arguments["interaction_id"], "event": arguments.get("event") or arguments}
    if name == "get_interaction":
        return {"interaction_id": arguments["interaction_id"]}
    if name == "list_interaction_events":
        return {
            "interaction_id": arguments["interaction_id"],
            "cursor": arguments.get("cursor"),
            "limit": arguments.get("limit", 100),
        }
    if name == "check_report_completeness":
        return {"interaction_id": arguments["interaction_id"]}
    if name == "export_interaction_report":
        return {
            "interaction_id": arguments["interaction_id"],
            "formats": arguments.get("formats"),
            "through_seq": arguments.get("through_seq"),
        }
    if name in {"create_study", "register_dataset", "record_hypothesis", "create_experiment", "register_extension", "record_interpretation", "compare_conditions", "evaluate_hypothesis", "inspect_evidence"}:
        return {"spec": arguments} if name != "inspect_evidence" else {"query": arguments}
    if name == "run_workflow":
        return {"spec": arguments["spec"], "idempotency_key": arguments["idempotency_key"]}
    if name == "list_capabilities":
        return {}
    return arguments


def serve(root: Path) -> None:
    service = ExperimentService(root, start_worker=True)
    try:
        _stdio(service)
    finally:
        service.close()


def _stdio(service: ExperimentService) -> None:
    while True:
        header = sys.stdin.readline()
        if not header:
            return
        if not header.lower().startswith("content-length:"):
            continue
        length = int(header.split(":", 1)[1].strip())
        blank = sys.stdin.readline()
        if blank not in {"\r\n", "\n"}:
            while blank not in {"\r\n", "\n", ""}:
                blank = sys.stdin.readline()
        body = sys.stdin.read(length)
        message = json.loads(body)
        if message.get("method") == "notifications/initialized":
            continue
        try:
            result = dispatch(service, message.get("method"), message.get("params"))
            response = {"jsonrpc": "2.0", "id": message.get("id"), "result": result}
        except Exception as exc:
            response = {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "error": {"code": -32000, "message": str(exc)},
            }
        payload = json.dumps(response).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
        sys.stdout.buffer.flush()


def main() -> None:
    root = Path(os.environ.get("DREAMREADER_AGENT_ROOT", "agent_runs"))
    serve(root)


if __name__ == "__main__":
    main()
