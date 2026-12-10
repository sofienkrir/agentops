"""Application errors and their HTTP mapping.

Every error response has the same JSON shape:

    {"error": {"code": "document_not_found", "message": "...", "details": {...}}}
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_error"


class PayloadTooLarge(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedFile(AppError):
    status_code = 415
    code = "unsupported_file"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class ProviderError(AppError):
    """The LLM provider failed (network, auth, invalid output)."""

    status_code = 502
    code = "provider_error"


def error_body(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details or {}}}
