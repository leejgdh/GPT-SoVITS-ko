from __future__ import annotations

import mimetypes
from dataclasses import replace
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator

from src.dataset.files import audio_duration
from src.server.deletion import DeleteResult, delete_each
from src.server.paths import PROJECT_ROOT, validate_name
from src.server.stage_access import edit_voice, require_unreferenced
from src.server.state import context_of
from src.voices.labels import LABEL_STATES, read_labels, remove_labels, vocal_label_path, write_labels

router = APIRouter()


def _reject_field_breakers(value: str) -> str:
    if "|" in value or "\n" in value or "\r" in value:
        msg = "'|' 와 개행은 사용할 수 없습니다"
        raise ValueError(msg)
    return value


class LabelUpdateRequest(BaseModel):
    text: str
    lang: str | None = None

    _check_text = field_validator("text")(_reject_field_breakers)

    @field_validator("lang")
    @classmethod
    def _check_lang(cls, v: str | None) -> str | None:
        return v if v is None else _reject_field_breakers(v)


class LabelStateRequest(BaseModel):
    state: str


class LabelsDelete(BaseModel):
    audio_files: list[str] = Field(min_length=1, max_length=1000)


def _label_path_of(request: Request, name: str) -> Path:
    return vocal_label_path(Path(context_of(request).config.voices_dir) / validate_name(name, "voice 이름"))


def _labels_missing(name: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"message": f"라벨 파일을 찾을 수 없습니다: {name}"})


def _index_out_of_range(index: int, total: int) -> JSONResponse:
    return JSONResponse(status_code=404, content={"message": f"인덱스 범위 초과: {index} (총 {total}개)"})


@router.get("/voices/{name}/labels")
async def list_labels(request: Request, name: str):
    """voice의 ASR 라벨 목록을 반환한다."""
    label_path = _label_path_of(request, name)
    if not label_path.is_file():
        return _labels_missing(name)

    labels = read_labels(label_path)
    counts = dict.fromkeys(LABEL_STATES, 0)
    for label in labels:
        counts[label.state] += 1

    return JSONResponse(content={
        "voice": name,
        "total": len(labels),
        "counts": counts,
        "labels": [
            {
                "index": i,
                "audio_file": label.audio_file,
                "duration": audio_duration(PROJECT_ROOT / label.path, 1),
                "lang": label.lang,
                "text": label.text,
                "state": label.state,
            }
            for i, label in enumerate(labels)
        ],
    })


@router.get("/voices/{name}/labels/{index}/audio")
async def get_label_audio(request: Request, name: str, index: int):
    """라벨에 해당하는 오디오 파일을 스트리밍한다."""
    label_path = _label_path_of(request, name)
    if not label_path.is_file():
        return _labels_missing(name)

    labels = read_labels(label_path)
    if not 0 <= index < len(labels):
        return _index_out_of_range(index, len(labels))

    audio_path = PROJECT_ROOT / labels[index].path
    if not audio_path.is_file():
        return JSONResponse(
            status_code=404,
            content={"message": f"오디오 파일을 찾을 수 없습니다: {audio_path}"},
        )

    media_type = mimetypes.guess_type(audio_path)[0] or "application/octet-stream"
    return FileResponse(audio_path, media_type=media_type)


@router.put("/voices/{name}/labels/{index}")
async def update_label(
    request: Request, name: str, index: int, body: LabelUpdateRequest,
):
    """라벨의 텍스트(및 언어)를 수정한다."""
    async with edit_voice(request, name):
        label_path = _label_path_of(request, name)
        if not label_path.is_file():
            return _labels_missing(name)

        labels = read_labels(label_path)
        if not 0 <= index < len(labels):
            return _index_out_of_range(index, len(labels))

        lang = labels[index].lang if body.lang is None else body.lang
        labels[index] = replace(labels[index], text=body.text, lang=lang)
        write_labels(label_path, labels)

    logger.info("라벨 수정: voice={}, index={}, text='{}'", name, index, body.text)
    return JSONResponse(content={
        "message": "수정 완료",
        "index": index,
        "text": body.text,
        "lang": lang,
    })


@router.patch("/voices/{name}/labels/{index}/state")
async def update_label_state(
    request: Request, name: str, index: int, body: LabelStateRequest,
):
    """라벨의 상태를 변경한다 (pending/approved/rejected)."""
    if body.state not in LABEL_STATES:
        return JSONResponse(
            status_code=400,
            content={
                "message": f"유효하지 않은 상태: {body.state}"
                f" (허용: {', '.join(sorted(LABEL_STATES))})",
            },
        )

    async with edit_voice(request, name):
        label_path = _label_path_of(request, name)
        if not label_path.is_file():
            return _labels_missing(name)

        labels = read_labels(label_path)
        if not 0 <= index < len(labels):
            return _index_out_of_range(index, len(labels))

        old_state = labels[index].state
        labels[index] = replace(labels[index], state=body.state)
        write_labels(label_path, labels)

    logger.info("라벨 상태 변경: voice={}, index={}, {} → {}", name, index, old_state, body.state)
    return JSONResponse(content={
        "message": "상태 변경 완료",
        "index": index,
        "old_state": old_state,
        "new_state": body.state,
    })


@router.delete("/voices/{name}/labels", response_model=DeleteResult)
async def delete_labels(request: Request, name: str, body: LabelsDelete) -> DeleteResult:
    """라벨들을 그 오디오 파일과 함께 삭제한다. 목록에 없거나 합성이 쓰고 있는 음성은 지우지 않고 ``failed`` 에 담는다."""
    async with edit_voice(request, name):
        label_path = _label_path_of(request, name)
        if not label_path.is_file():
            raise HTTPException(404, detail=f"라벨 파일을 찾을 수 없습니다: {name}")
        voice_dir = Path(context_of(request).config.voices_dir) / name

        async def delete(audio_file: str) -> None:
            paths = {PROJECT_ROOT / label.path for label in read_labels(label_path) if label.audio_file == audio_file}
            if not paths:
                raise HTTPException(404, detail=f"라벨을 찾을 수 없습니다: {audio_file}")
            for path in paths:
                require_unreferenced(voice_dir, path)
            for path in paths:
                path.unlink(missing_ok=True)
            remove_labels(label_path, audio_file)

        return await delete_each(body.audio_files, delete)
