from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from src.server.paths import PROJECT_ROOT

router = APIRouter()

_REVIEW_HTML = PROJECT_ROOT / "tools" / "label-review.html"
_DEMO_HTML = PROJECT_ROOT / "tools" / "tts-demo.html"


@router.get("/health")
async def health():
    """헬스체크 엔드포인트."""
    return {"status": "ok"}


@router.get("/review", response_class=HTMLResponse)
async def review_page():
    """라벨 검수 UI를 서빙한다."""
    with open(_REVIEW_HTML, encoding="utf-8") as f:
        html = f.read()
    html = html.replace(
        'value="http://localhost:9880"',
        'value=""',
    )
    html = html.replace(
        "document.addEventListener('DOMContentLoaded', connect);",
        "document.addEventListener('DOMContentLoaded', () => {"
        " $('#server-url').value = window.location.origin;"
        " connect();"
        " });",
    )
    return HTMLResponse(content=html)


@router.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """TTS 데모 UI 를 서빙한다. 텍스트 입력 → voice/emotion 선택 → inline 재생."""
    with open(_DEMO_HTML, encoding="utf-8") as f:
        return HTMLResponse(content=f.read())
