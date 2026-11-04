"""Domain failures shared by REST and tool callers; unexpected bugs remain 500s."""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class DomainError(Exception):
    status_code = 500
    code = "internal_error"


class NotFound(DomainError, KeyError):
    status_code = 404
    code = "not_found"


class Conflict(DomainError, ValueError):
    status_code = 409
    code = "conflict"


class StateIntegrityError(Conflict):
    code = "state_integrity_error"


class Invalid(DomainError, ValueError):
    status_code = 400
    code = "invalid"


class BudgetExceeded(DomainError):
    status_code = 403
    code = "budget_exceeded"


class NotImplemented(DomainError):
    status_code = 501
    code = "not_implemented"


class Unauthorized(DomainError):
    status_code = 401
    code = "unauthorized"


class PayloadTooLarge(DomainError):
    status_code = 413
    code = "payload_too_large"


class ErrorResponse(BaseModel):
    detail: str
    code: str
    request_id: str


async def domain_error_handler(request: Request, exc: DomainError) -> JSONResponse:
    return error_response(exc, request.scope.get("request_id", ""))


async def request_validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Keep the generated 422 contract (loc/msg/type) without echoing request data.
    # Echoing a rejected NaN/Infinity value would itself fail JSON serialization.
    return JSONResponse(
        status_code=422,
        content={"detail": [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]},
    )


def error_response(exc: DomainError, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            detail=str(exc.args[0]) if exc.args else exc.code, code=exc.code, request_id=request_id
        ).model_dump(),
        headers={"WWW-Authenticate": "Bearer"} if isinstance(exc, Unauthorized) else None,
    )


# Every router advertises the same domain-error contract. Pydantic's 422 response
# remains the framework's separate, generated validation contract.
ERROR_RESPONSES = {code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 409, 413, 500, 501)}
