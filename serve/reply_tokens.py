"""serve/reply_tokens.py - the ids the model wrote, for the next prompt of the same conversation (#360).

A text splits into tokens in more than one way, and the model does not always write the split encode() gives (often in
Thai).  The next prompt is built from the reply's text, so its ids differed inside the reply and the engine read the
reply again.  ReplyTokens keeps the last prompts with their replies; respell() gives a new prompt their ids as far as
its text is the same.  The text never changes.
"""
from __future__ import annotations

import threading
from array import array

KEEP = 512               # conversations kept: many, as every short one-off request takes one too
TOKENS = 4_000_000       # and at most this many ids in all (16 MB); the oldest leave first
STEP = 4096              # ids compared at once where both are the same (array slices compare in C)


class ReplyTokens:
    def __init__(self, tok, tokens: int = TOKENS):
        self.bytes = getattr(tok, "token_bytes", None)              # None (the tests' byte tokenizer): nothing to do
        self.tokens = tokens
        # A control token matches only itself, never a text that reads like it
        self.atomic = frozenset((getattr(tok, "special_tokens", None) or {}).values())
        self.kept: list[array] = []                                 # the latest last
        self.lock = threading.Lock()

    def remember(self, ids, reply):
        """The prompt `ids` was answered with `reply`.  It replaces the prompt's own earlier turns."""
        if self.bytes is None or not reply:
            return
        new = array("i", ids) + array("i", reply)
        with self.lock:
            kept = [k for k in self.kept if new[:len(k)] != k][-(KEEP - 1):] + [new]
            total = sum(map(len, kept))
            while total > self.tokens and len(kept) > 1:
                total -= len(kept.pop(0))
            self.kept = kept

    def respell(self, ids: list[int]) -> list[int]:
        with self.lock:
            kept = list(self.kept)
        if not kept:
            return ids
        new = array("i", ids)
        n, m, best = max(((*self._same_text(k, new)[::-1], k) for k in reversed(kept)), key=lambda x: x[0])
        return best[:m].tolist() + ids[n:]

    def _same_text(self, old: array, new: array) -> tuple[int, int]:
        """The longest (i, j) such that old[:i] and new[:j] are the same text and the same control tokens."""
        i = j = 0
        while True:
            step = STEP
            while step:                                             # the same ids: a block at a time, then smaller ones
                a = old[i:i + step]
                if len(a) == step and a == new[j:j + step]:
                    i, j = i + step, j + step
                else:
                    step //= 2
            x, y, a, b = i, j, b"", b""                             # the same text in other tokens: to where both end one
            while x == i or a or b:
                ours = len(a) <= len(b)
                side, at = (old, x) if ours else (new, y)
                if at >= len(side) or side[at] in self.atomic:
                    return i, j
                try:
                    piece = self.bytes(side[at])
                except (LookupError, ValueError):                   # an id outside the vocabulary
                    return i, j
                if ours:
                    a, x = a + piece, x + 1
                else:
                    b, y = b + piece, y + 1
                k = min(len(a), len(b))
                if a[:k] != b[:k]:
                    return i, j
                a, b = a[k:], b[k:]
            i, j = x, y
