import re

_FULL_WIDTH = str.maketrans("！？。，", "!?.,")
_STOPS = "!?….,、！？。，"
_RUN = re.compile(r"[!?….,\-！？。，]{2,}")
_CARET = re.compile(r"^\s*\^+\s*|\s*\^+")
_BULLET = re.compile(r"(?m)^[ \t]*-(?!\d)[ \t]*")
_SINGLE_QUOTE = re.compile(r"(?<![A-Za-z])['‘’＇]|['‘’＇](?![A-Za-z])")
_ELLIPSIS = re.compile(r"…|\.{2,}")
_JOINER = (
    r"(?<=\d)[ \t]*~[ \t]*(?=\d)"
    r"|(?<=\d)[/:](?=\d)"
    r"|(?<=[A-Za-z0-9])–(?=[A-Za-z0-9])"
)
_MARK = r"""["“”`´＂*＊/／\\|~～–—―:：;；·•()（）\[\]{}<>《》〈〉「」『』【】]"""
_PAUSE = re.compile(rf"(?:{_JOINER})|(?P<pause>[ \t]*(?:(?!{_JOINER}){_MARK}[ \t]*)+)")


def _to_comma(match: re.Match[str]) -> str:
    if match.group("pause") is None:
        return match.group()
    text = match.string
    before = text[match.start() - 1] if match.start() else "\n"
    after = text[match.end()] if match.end() < len(text) else "\n"
    if before == "\n" or after == "\n" or after in _STOPS:
        return ""
    return " " if before in _STOPS else ", "


def _reduce(match: re.Match[str]) -> str:
    run = match.group().translate(_FULL_WIDTH)
    ellipsis = _ELLIPSIS.search(run)
    mark = "?" if "?" in run else "!" if "!" in run else ""
    if ellipsis is None:
        return mark or run[0]
    if mark and re.search(r"[!?]", run).start() < ellipsis.start():
        return mark + "…"
    return "…" + mark


def normalize_punctuation(text: str) -> str:
    text = _CARET.sub("", text)
    text = _SINGLE_QUOTE.sub("", text)
    text = _BULLET.sub("", text)
    text = _PAUSE.sub(_to_comma, text)
    return _RUN.sub(_reduce, text)
