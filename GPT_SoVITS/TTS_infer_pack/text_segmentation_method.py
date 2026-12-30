import re
from collections.abc import Callable, Collection

punctuation = set(["!", "?", "…", ",", ".", "-", " "])
METHODS = dict()


def get_method(name: str) -> Callable:
    method = METHODS.get(name, None)
    if method is None:
        raise ValueError(f"Method {name} not found")
    return method


def get_method_names() -> list:
    return list(METHODS.keys())


def register_method(name):
    def decorator(func):
        METHODS[name] = func
        return func

    return decorator


splits = {
    "，",
    "。",
    "？",
    "！",
    ",",
    ".",
    "?",
    "!",
    "~",
    ":",
    "：",
    "—",
    "…",
}

_CLAUSE_MARKS = frozenset({",", ".", ";", "?", "!", "、", "，", "。", "？", "！", "：", "…"})
_GROUPED_NUMBER = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?!\d)")
_MARK_BETWEEN_DIGITS = re.compile(r"(?<=\d)[.:](?=\d)")
_NUMBER = re.compile(r"\d+(?:[.,:/~-]\d+)*")
MAX_SEGMENT_CHARS = 510


def _marks_in_numbers(text: str) -> set[int]:
    positions = {match.start() for match in _MARK_BETWEEN_DIGITS.finditer(text)}
    for number in _GROUPED_NUMBER.finditer(text):
        positions.update(i for i in range(number.start(), number.end()) if text[i] == ",")
    return positions


def split_after_marks(text: str, marks: Collection[str]) -> list[str]:
    in_numbers = _marks_in_numbers(text)
    pieces = []
    start = 0
    for i, char in enumerate(text):
        if char in marks and i not in in_numbers:
            pieces.append(text[start : i + 1])
            start = i + 1
    if start < len(text):
        pieces.append(text[start:])
    return pieces


def split_big_text(text: str, max_len: int = MAX_SEGMENT_CHARS) -> list[str]:
    pieces = []
    while len(text) > max_len:
        cut = _cut_position(text, max_len)
        pieces.append(text[:cut])
        text = text[cut:]
    if text:
        pieces.append(text)
    return pieces


def _cut_position(text: str, max_len: int) -> int:
    in_numbers = _marks_in_numbers(text)
    after_marks = [i + 1 for i in range(max_len) if text[i] in splits and i not in in_numbers]
    if after_marks:
        return after_marks[-1]
    after_spaces = [i + 1 for i in range(max_len) if text[i].isspace()]
    if after_spaces:
        return after_spaces[-1]
    for number in _NUMBER.finditer(text):
        if number.start() >= max_len:
            break
        if 0 < number.start() and number.end() > max_len:
            return number.start()
    return max_len


def split(todo_text):
    todo_text = todo_text.replace("……", "。").replace("——", "，")
    if todo_text[-1] not in splits:
        todo_text += "。"
    return split_after_marks(todo_text, splits)


@register_method("cut0")
def cut0(inp):
    return inp


@register_method("cut1")
def cut1(inp):
    inp = inp.strip("\n")
    inps = split(inp)
    split_idx = list(range(0, len(inps), 4))
    split_idx[-1] = None
    if len(split_idx) > 1:
        opts = []
        for idx in range(len(split_idx) - 1):
            opts.append("".join(inps[split_idx[idx] : split_idx[idx + 1]]))
    else:
        opts = [inp]
    opts = [item for item in opts if not set(item).issubset(punctuation)]
    return "\n".join(opts)


@register_method("cut2")
def cut2(inp):
    inp = inp.strip("\n")
    inps = split(inp)
    if len(inps) < 2:
        return inp
    opts = []
    summ = 0
    tmp_str = ""
    for i in range(len(inps)):
        summ += len(inps[i])
        tmp_str += inps[i]
        if summ > 50:
            summ = 0
            opts.append(tmp_str)
            tmp_str = ""
    if tmp_str != "":
        opts.append(tmp_str)
    if len(opts) > 1 and len(opts[-1]) < 50:
        opts[-2] = opts[-2] + opts[-1]
        opts = opts[:-1]
    opts = [item for item in opts if not set(item).issubset(punctuation)]
    return "\n".join(opts)


@register_method("cut3")
def cut3(inp):
    inp = inp.strip("\n")
    opts = ["%s" % item for item in inp.strip("。").split("。")]
    opts = [item for item in opts if not set(item).issubset(punctuation)]
    return "\n".join(opts)


@register_method("cut4")
def cut4(inp):
    inp = inp.strip("\n")
    opts = [item.rstrip(".") for item in split_after_marks(inp, {"."})]
    opts = [item for item in opts if not set(item).issubset(punctuation)]
    return "\n".join(opts)


@register_method("cut5")
def cut5(inp):
    inp = inp.strip("\n")
    opt = [item for item in split_after_marks(inp, _CLAUSE_MARKS) if not set(item).issubset(_CLAUSE_MARKS)]
    return "\n".join(opt)
