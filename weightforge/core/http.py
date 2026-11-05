"""Bounded JSON request ingestion and credential-free structured request logs."""

import json
import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from weightforge.config import get_settings
from weightforge.core.errors import DomainError, Invalid, PayloadTooLarge, error_response

logger = logging.getLogger("weightforge.http")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {"level": record.levelname, "event": record.getMessage()}
        for key in ("request_id", "method", "path", "status", "duration_ms", "error_type"):
            if hasattr(record, key):
                event[key] = getattr(record, key)
        # No headers, bodies, query strings or exception messages: these may hold secrets.
        return json.dumps(event)


def configure_logging() -> logging.Handler:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return handler


class RequestMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex
        scope["request_id"] = request_id
        started = time.perf_counter()
        status = 500
        response_started = False
        error_type = None

        async def send_response(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                status = message["status"]
                response_started = True
                message["headers"] = [
                    (key, value) for key, value in message.get("headers", []) if key.lower() != b"x-request-id"
                ] + [(b"x-request-id", request_id.encode("ascii"))]
            await send(message)

        try:
            settings = get_settings()
            factor_upload = scope["path"] == "/api/v1/transforms/factors" and scope["method"] == "POST"
            dataset_upload = scope["path"] == "/api/v1/datasets/import" and scope["method"] == "POST"
            wfpatch_upload = (
                scope["path"] in {"/api/v1/catalog/import", "/api/v1/catalog/archives/import"}
                and scope["method"] == "POST"
            )
            default_limit = (
                settings.max_factor_upload_bytes
                if factor_upload
                else settings.max_dataset_upload_bytes
                if dataset_upload
                else settings.max_wfpatch_upload_bytes
                if wfpatch_upload
                else settings.max_request_body_bytes
            )
            limit = min(
                default_limit,
                settings.request_body_limits.get(scope["path"], default_limit),
            )
            lengths = [value for key, value in scope["headers"] if key.lower() == b"content-length"]
            if lengths:
                if len(lengths) != 1 or not lengths[0].isdigit():
                    raise Invalid("Invalid Content-Length header.")
                # Compare digit counts before int(): Python deliberately refuses
                # enormous integer strings, and these are oversized bodies anyway.
                lengths[0] = lengths[0].lstrip(b"0") or b"0"
                if len(lengths[0]) > len(str(limit)):
                    raise PayloadTooLarge(f"Request body exceeds {limit} bytes.")
                if int(lengths[0]) > limit:
                    raise PayloadTooLarge(f"Request body exceeds {limit} bytes.")
            if factor_upload or dataset_upload or wfpatch_upload:
                size = 0
                line_number = 1

                async def limited_receive() -> Message:
                    nonlocal size, line_number
                    message = await receive()
                    if message["type"] == "http.request":
                        chunk = message.get("body", b"")
                        remaining = max(0, limit - size)
                        failing_line = line_number + chunk[:remaining].count(b"\n")
                        size += len(chunk)
                        line_number += chunk.count(b"\n")
                        if size > limit:
                            prefix = f"Line {failing_line}: " if dataset_upload else ""
                            raise PayloadTooLarge(f"{prefix}Upload exceeds {limit} bytes.")
                        if not message.get("more_body", False) and lengths and size != int(lengths[0]):
                            raise Invalid("Content-Length does not match the request body.")
                    return message

                # Upload routes authenticate before reading, stream into a
                # temporary file, and never publishes until this bounded stream ends.
                await self.app(scope, limited_receive, send_response)
                return
            # These endpoints accept bounded JSON. Read before dispatch so a route
            # cannot commit a mutation before an oversized trailing chunk is seen.
            body_buffer = bytearray()
            size = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > limit:
                    raise PayloadTooLarge(f"Request body exceeds {limit} bytes.")
                body_buffer.extend(chunk)
                if not message.get("more_body", False):
                    break
            if lengths and size != int(lengths[0]):
                raise Invalid("Content-Length does not match the request body.")
            body = bytes(body_buffer)
            delivered = False

            async def replay() -> Message:
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}

            await self.app(scope, replay, send_response)
        except DomainError as exc:
            if response_started:
                raise
            await error_response(exc, request_id)(scope, receive, send_response)
        except Exception as exc:
            error_type = type(exc).__name__
            if response_started:
                raise
            await error_response(DomainError("Internal server error."), request_id)(scope, receive, send_response)
        finally:
            logger.log(
                logging.ERROR if status >= 500 else logging.INFO,
                "request_complete",
                extra={
                    "request_id": request_id,
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    "error_type": error_type,
                },
            )
