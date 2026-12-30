from __future__ import annotations

from fastapi.responses import JSONResponse


def error_body(
    message: str, *, error_type: str, param: str | None = None, code: str | None = None,
) -> dict:
    return {"error": {"message": message, "type": error_type, "param": param, "code": code}}


def openai_error(
    status_code: int, message: str, *,
    param: str | None = None, code: str | None = None,
    error_type: str = "invalid_request_error",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=error_body(message, error_type=error_type, param=param, code=code),
    )


def suspended_error() -> JSONResponse:
    return openai_error(
        503, "학습 작업이 진행 중이라 지금은 합성할 수 없습니다. 작업이 끝난 뒤 다시 요청하세요.",
        error_type="server_error", code="training_in_progress",
    )
