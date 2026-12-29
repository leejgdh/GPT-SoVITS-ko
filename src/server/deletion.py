from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from fastapi import HTTPException
from pydantic import BaseModel, Field


class DeleteFailure(BaseModel):
    """지우지 못한 대상과 이유."""

    ref: str
    detail: str


class DeleteResult(BaseModel):
    """여러 대상을 지운 결과."""

    deleted: int
    failed: list[DeleteFailure] = Field(default_factory=list)


async def delete_each(refs: Sequence[str], delete: Callable[[str], Awaitable[None]]) -> DeleteResult:
    unique = list(dict.fromkeys(refs))
    failed: list[DeleteFailure] = []
    for ref in unique:
        try:
            await delete(ref)
        except HTTPException as exc:
            failed.append(DeleteFailure(ref=ref, detail=str(exc.detail)))
    return DeleteResult(deleted=len(unique) - len(failed), failed=failed)
