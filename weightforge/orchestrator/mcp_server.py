"""WeightForge Model Context Protocol (MCP) JSON-RPC 2.0 server (stdio and HTTP transports)."""

import asyncio
import json
import sys
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from weightforge.config import get_settings
from weightforge.core.errors import BudgetExceeded, Conflict, DomainError, Invalid, NotFound, PayloadTooLarge
from weightforge.core.singletons import singleton
from weightforge.orchestrator.agent_protocol import ToolCallRequest, get_agent_protocol
from weightforge.orchestrator.lineage_tracker import get_lineage_tracker
from weightforge.orchestrator.tool_schemas import TOOL_SCHEMA_MODELS, list_tool_definitions

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_SESSION_ID = "mcp-default"


class MCPJsonRpcRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    jsonrpc: str = Field("2.0", pattern=r"^2\.0$")
    id: int | str | None = None
    method: str = Field(..., min_length=1, max_length=128)
    params: dict[str, Any] | None = None


class MCPServer:
    """MCP JSON-RPC 2.0 protocol handler backed by the unified WeightForge tool layer."""

    async def _ensure_session(self, session_id: str, model_id: str | None = None) -> str:
        tracker = get_lineage_tracker()
        session = await tracker.get_session(session_id)
        if not session:
            await tracker.create_session(
                session_id=session_id,
                hypothesis=f"MCP agent session ({session_id})",
                model_id=model_id or "global",
                max_tool_calls=100,
                max_token_budget=128000,
                max_forward_passes=512,
                max_sequences=1024,
                max_input_tokens=32768,
            )
        return session_id

    async def handle_rpc_payload(self, raw_payload: bytes | str | dict[str, Any]) -> dict[str, Any] | None:
        max_bytes = get_settings().max_request_body_bytes
        req_id: int | str | None = None
        try:
            if isinstance(raw_payload, (bytes, str)):
                encoded = raw_payload.encode("utf-8") if isinstance(raw_payload, str) else raw_payload
                if len(encoded) > max_bytes:
                    return self._error_response(None, -32600, f"Payload exceeds {max_bytes} byte limit")
                parsed_json = json.loads(encoded.decode("utf-8"))
            elif isinstance(raw_payload, dict):
                encoded_str = json.dumps(raw_payload)
                if len(encoded_str.encode("utf-8")) > max_bytes:
                    return self._error_response(
                        raw_payload.get("id"), -32600, f"Payload exceeds {max_bytes} byte limit"
                    )
                parsed_json = raw_payload
            else:
                return self._error_response(None, -32600, "Invalid JSON-RPC request")

            if isinstance(parsed_json, dict):
                req_id = parsed_json.get("id")
            rpc = MCPJsonRpcRequest.model_validate(parsed_json)
        except json.JSONDecodeError:
            return self._error_response(req_id, -32700, "Parse error")
        except (ValidationError, UnicodeError, TypeError, ValueError):
            return self._error_response(req_id, -32600, "Invalid JSON-RPC request")

        # Notifications (no id) do not return a response
        if rpc.id is None and rpc.method.startswith("notifications/"):
            return None

        try:
            result = await self._dispatch_method(rpc.method, rpc.params or {})
            return {"jsonrpc": "2.0", "id": rpc.id, "result": result}
        except KeyError as exc:
            return self._error_response(rpc.id, -32601, f"Method not found: {exc.args[0]}")
        except (Invalid, PayloadTooLarge) as exc:
            return self._error_response(rpc.id, -32602, str(exc))
        except BudgetExceeded as exc:
            return self._error_response(rpc.id, -32003, str(exc))
        except NotFound as exc:
            return self._error_response(rpc.id, -32004, str(exc))
        except Conflict as exc:
            return self._error_response(rpc.id, -32009, str(exc))
        except DomainError as exc:
            return self._error_response(rpc.id, -32000, str(exc))
        except (RuntimeError, ValueError, TypeError, OSError):
            return self._error_response(rpc.id, -32603, "Internal MCP error")

    async def _dispatch_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "weightforge-mcp", "version": "0.1.0"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            tools = []
            for tool in list_tool_definitions():
                tools.append(
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                        "annotations": {"destructiveHint": tool.mutating, "readOnlyHint": not tool.mutating},
                    }
                )
            return {"tools": tools}
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(name, str) or name not in TOOL_SCHEMA_MODELS:
                raise Invalid(f"Unknown or unsupported MCP tool: {name!r}")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                raise Invalid("MCP tool arguments must be a JSON object")

            args_copy = dict(arguments)
            session_id = str(args_copy.pop("session_id", DEFAULT_MCP_SESSION_ID))
            approval_id_val = args_copy.pop("approval_id", None)
            model_hint = None if name == "load_model" else args_copy.get("model_id")
            await self._ensure_session(session_id, model_id=str(model_hint) if model_hint else None)

            req = ToolCallRequest(
                session_id=session_id,
                tool_name=name,  # type: ignore[arg-type]
                tool_arguments=args_copy,
                approval_id=str(approval_id_val) if approval_id_val else None,
            )
            resp = await get_agent_protocol().handle_tool_call(req)
            compact_payload = {
                "call_id": resp.call_id,
                "tool_name": resp.tool_name,
                "summary": resp.summary,
                "budget_spent": resp.budget_spent.model_dump(mode="json"),
            }
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(compact_payload, ensure_ascii=False),
                    }
                ],
                "structuredContent": compact_payload,
                "isError": False,
            }
        raise KeyError(method)

    @staticmethod
    def _error_response(req_id: int | str | None, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": code, "message": message},
        }


@singleton
def get_mcp_server() -> MCPServer:
    return MCPServer()


async def run_mcp_stdio_loop(in_stream=None, out_stream=None) -> None:
    """Run the MCP JSON-RPC 2.0 server over line-delimited stdio."""
    import torch

    torch.use_deterministic_algorithms(True)
    get_settings().ensure_dirs()
    reader = in_stream or sys.stdin
    writer = out_stream or sys.stdout
    server = get_mcp_server()
    max_bytes = get_settings().max_request_body_bytes

    while True:
        line = await asyncio.to_thread(reader.readline, max_bytes + 1)
        if not line:
            break
        if len(line.encode("utf-8") if isinstance(line, str) else line) > max_bytes:
            err = server._error_response(None, -32600, f"Payload exceeds {max_bytes} byte limit")
            writer.write(json.dumps(err) + "\n")
            writer.flush()
            continue
        stripped = line.strip()
        if not stripped:
            continue
        response = await server.handle_rpc_payload(stripped)
        if response is not None:
            writer.write(json.dumps(response, ensure_ascii=False) + "\n")
            writer.flush()
