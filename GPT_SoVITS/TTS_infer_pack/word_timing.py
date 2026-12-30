from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise

import numpy as np

from text import english, symbols2
from TTS_infer_pack.text_segmentation_method import splits

_PAUSE_PHONES = frozenset({"空", "停", *symbols2.punctuation})
_EDGE_MARKS = "".join(splits) + "\"'“”‘’()[]{}<>《》「」『』"
_ATTENTION_FLOOR = 1e-4
_HOP_SECONDS = 0.005
_PAUSE_SECONDS = 0.05
_SILENCE_RATIO = 0.03
_SEARCH_MARGIN_SECONDS = 0.04
_TAIL_SECONDS = 0.4


@dataclass(frozen=True)
class LanguagePiece:
    text: str
    language: str
    norm_text: str
    phone_count: int
    word2ph: list[int] | None


@dataclass(frozen=True)
class WordPhones:
    text: str
    start: int
    stop: int


@dataclass(frozen=True)
class WordTime:
    text: str
    start: float
    end: float

    def shifted(self, seconds: float) -> WordTime:
        return replace(self, start=self.start + seconds, end=self.end + seconds)


@dataclass(frozen=True)
class _Block:
    written_start: int
    written_stop: int
    spoken_start: int
    spoken_stop: int

    @property
    def is_one_sided(self) -> bool:
        return self.written_start == self.written_stop or self.spoken_start == self.spoken_stop

    def joined(self, following: _Block) -> _Block:
        return _Block(self.written_start, following.written_stop, self.spoken_start, following.spoken_stop)


def locate_words(pieces: list[LanguagePiece]) -> list[WordPhones]:
    words: list[WordPhones] = []
    offset = 0
    open_ended = False
    for piece in pieces:
        found = [WordPhones(w.text, w.start + offset, w.stop + offset) for w in _words_in(piece)]
        if open_ended and words and found and not piece.text[:1].isspace():
            head, tail = words.pop(), found.pop(0)
            words.append(WordPhones(head.text + tail.text, head.start, tail.stop))
        words.extend(found)
        offset += piece.phone_count
        open_ended = not piece.text[-1:].isspace()
    return words


def _words_in(piece: LanguagePiece) -> list[WordPhones]:
    counts = _phones_by_char(piece)
    if counts is None:
        text = piece.text.strip()
        return [WordPhones(text, 0, piece.phone_count)] if text else []
    lead = piece.phone_count - sum(counts)
    ends = [lead, *(lead + total for total in accumulate(counts))]
    spoken = [
        WordPhones(match.group(), ends[match.start()], ends[match.end()])
        for match in re.finditer(r"\S+", piece.norm_text)
    ]
    return _pair(piece.text.split(), spoken)


def _phones_by_char(piece: LanguagePiece) -> list[int] | None:
    if piece.word2ph is not None:
        return piece.word2ph
    if piece.language != "en":
        return None
    counts = [0] * len(piece.norm_text)
    position = 0
    for token, phones in english.g2p_by_token(piece.norm_text):
        found = piece.norm_text.find(token, position)
        if found < 0:
            return None
        counts[found] += len(phones)
        position = found + len(token)
    return counts


def _pair(written: list[str], spoken: list[WordPhones]) -> list[WordPhones]:
    matcher = difflib.SequenceMatcher(
        None, [_bare(w).lower() for w in written], [_bare(w.text).lower() for w in spoken], autojunk=False,
    )
    blocks: list[_Block] = []
    for _, i1, i2, j1, j2 in matcher.get_opcodes():
        if i2 - i1 == j2 - j1:
            found = [_Block(i, i + 1, j, j + 1) for i, j in zip(range(i1, i2), range(j1, j2))]
        else:
            found = [_Block(i1, i2, j1, j2)]
        for block in found:
            if blocks and (block.is_one_sided or blocks[-1].is_one_sided):
                blocks[-1] = blocks[-1].joined(block)
            else:
                blocks.append(block)
    return [
        WordPhones(
            " ".join(written[b.written_start:b.written_stop]),
            spoken[b.spoken_start].start, spoken[b.spoken_stop - 1].stop,
        )
        for b in blocks if not b.is_one_sided
    ]


def _bare(text: str) -> str:
    return text.strip().strip(_EDGE_MARKS).strip()


def time_words(
    attention: np.ndarray, phones: list[int], words: list[WordPhones], samples: np.ndarray, sample_rate: int,
) -> list[WordTime]:
    is_pause = np.array([symbols2.symbols[phone] in _PAUSE_PHONES for phone in phones])
    loudness = _loudness(samples, sample_rate)
    quiet = loudness < loudness.max() * _SILENCE_RATIO
    path = _follow(_share_pauses(attention, is_pause, _by_frame(quiet, len(attention)))) - 1
    frame_seconds = len(samples) / sample_rate / len(path)
    times: list[WordTime] = []
    for word in words:
        sounding = word.start + np.flatnonzero(~is_pause[word.start:word.stop])
        if sounding.size == 0:
            continue
        frames = np.flatnonzero((path >= sounding[0]) & (path <= sounding[-1]))
        if frames.size == 0:
            continue
        times.append(WordTime(
            _bare(word.text) or word.text, float(frames[0] * frame_seconds), float((frames[-1] + 1) * frame_seconds),
        ))
    return _snap_to_silence(times, loudness, quiet)


def _by_frame(flags: np.ndarray, frame_count: int) -> np.ndarray:
    centers = (np.arange(frame_count) + 0.5) * len(flags) / frame_count
    return flags[centers.astype(np.int64)]


def _share_pauses(attention: np.ndarray, is_pause: np.ndarray, is_quiet: np.ndarray) -> np.ndarray:
    total = attention[:, is_pause].sum(axis=1, keepdims=True) * is_quiet[:, None]
    shared = np.where(is_pause & is_quiet[:, None], total, attention)
    return np.concatenate((total, shared), axis=1)


def _follow(attention: np.ndarray) -> np.ndarray:
    scores = np.log(attention + _ATTENTION_FLOOR)
    frame_count, phone_count = scores.shape
    advanced = np.zeros((frame_count, phone_count), dtype=bool)
    best = np.full(phone_count, -np.inf)
    best[:2] = scores[0, :2]
    for frame in range(1, frame_count):
        moved = np.concatenate(([-np.inf], best[:-1]))
        advanced[frame] = moved > best
        best = np.maximum(moved, best) + scores[frame]
    phone = phone_count - 1 if frame_count >= phone_count else int(np.argmax(best))
    path = np.empty(frame_count, dtype=np.int64)
    for frame in range(frame_count - 1, -1, -1):
        path[frame] = phone
        phone -= int(advanced[frame, phone])
    return path


def _snap_to_silence(times: list[WordTime], loudness: np.ndarray, quiet: np.ndarray) -> list[WordTime]:
    loud = np.flatnonzero(~quiet)
    if not times or loud.size == 0:
        return times
    starts = [_hop(t.start) for t in times]
    ends = [_hop(t.end) for t in times]
    margin = _hop(_SEARCH_MARGIN_SECONDS)
    for i, (word, following) in enumerate(pairwise(times)):
        low = max(ends[i] - margin, starts[i] + 1)
        high = min(starts[i + 1] + margin, ends[i + 1] - 1)
        begin, end = _longest_run(quiet, low, high)
        if following.start - word.end > _PAUSE_SECONDS and end - begin >= margin:
            ends[i], starts[i + 1] = begin, end
        else:
            boundary = ends[i] + int(np.argmin(loudness[ends[i]:starts[i + 1] + 1]))
            ends[i] = starts[i + 1] = boundary
    starts[0] = min(max(starts[0], int(loud[0])), ends[0])
    reachable = loud[(loud > starts[-1]) & (loud < ends[-1] + _hop(_TAIL_SECONDS))]
    if reachable.size:
        ends[-1] = int(reachable[-1]) + 1
    return [
        WordTime(t.text, start * _HOP_SECONDS, end * _HOP_SECONDS) for t, start, end in zip(times, starts, ends)
    ]


def _hop(seconds: float) -> int:
    return round(seconds / _HOP_SECONDS)


def _loudness(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    hop = int(sample_rate * _HOP_SECONDS)
    count = -(-len(samples) // hop)
    energy = np.concatenate(([0.0], np.cumsum(samples.astype(np.float64) ** 2)))
    centers = np.arange(count) * hop + hop // 2
    low = np.clip(centers - hop, 0, len(samples))
    high = np.clip(centers + hop, 0, len(samples))
    return np.sqrt(np.maximum(energy[high] - energy[low], 0.0) / np.maximum(high - low, 1))


def _longest_run(flags: np.ndarray, low: int, high: int) -> tuple[int, int]:
    best = (low, low)
    begin = low
    for i in range(low, high + 1):
        if i == high or i >= len(flags) or not flags[i]:
            if i - begin > best[1] - best[0]:
                best = (begin, i)
            begin = i + 1
    return best
