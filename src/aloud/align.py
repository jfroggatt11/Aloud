"""CTC forced alignment and free decoding.

Forced alignment is a plain Viterbi pass over the standard CTC topology
(blank, t1, blank, t2, ..., blank), written in numpy so it ports anywhere
(torchaudio.functional.forced_align is deprecated).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .phones import LENGTH, VOWELS, Phone, Pron

# espeak symbols the model has no token for -> nearest token sequence.
FALLBACK = {"dz": ["d", "z"], "g": ["ɡ"]}


@dataclass
class TokenMap:
    """Expected model tokens for a passage, with ownership back to words/phones."""

    ids: list[int] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)
    owner: list[tuple[int, int]] = field(default_factory=list)  # (word index, phone index)
    substitutions: dict[str, str] = field(default_factory=dict)  # espeak -> model, for the report


def phone_tokens(p: Phone, vocab: dict[str, int], subs: dict[str, str]) -> list[str]:
    base = p.esym
    if p.long:
        # Reproduce how espeak wrote it (the model was trained on espeak output):
        # "tː" stays one token if the model has it, "ll" stays two tokens.
        if p.long_style == "mark" and base + LENGTH in vocab:
            return [base + LENGTH]
        if base[0] in VOWELS:  # vowel length the model has no token for: drop it
            subs[base + LENGTH] = base
            return phone_tokens(Phone(base), vocab, subs)
        if p.long_style == "mark":
            subs[base + LENGTH] = f"{base} {base}"
        one = phone_tokens(Phone(base), vocab, subs)
        return one + one
    if base in vocab:
        return [base]
    repl = FALLBACK.get(base)
    if repl and all(r in vocab for r in repl):
        subs[base] = " ".join(repl)
        return repl
    subs[base] = "<unk>"
    return ["<unk>"]


def build_token_map(prons: list[Pron], vocab: dict[str, int]) -> TokenMap:
    tm = TokenMap()
    for wi, pron in enumerate(prons):
        for pi, ph in enumerate(pron.phones):
            for t in phone_tokens(ph, vocab, tm.substitutions):
                tm.tokens.append(t)
                tm.ids.append(vocab[t])
                tm.owner.append((wi, pi))
    return tm


@dataclass
class Alignment:
    score: float  # Viterbi log-probability of the best path
    spans: list[tuple[int, int]]  # per target token: [first, last] frame of its *final* attempt
    path: np.ndarray  # per frame: target index, or -1 for blank
    abandoned: np.ndarray | None = None  # per frame: part of an attempt that was restarted
    restarts: list[tuple[int, int, int]] = field(default_factory=list)  # (frame, from token, to word)


RESTART_PENALTY = 12.0  # log-prob cost of going back to an earlier word
MAX_BACK = 6  # how many words back a restart may go


def forced_align(
    logp: np.ndarray,
    targets: list[int],
    blank: int,
    word_starts: list[int] | None = None,
    restart_penalty: float = RESTART_PENALTY,
    max_back: int = MAX_BACK,
) -> Alignment:
    """CTC Viterbi alignment of `targets` to `logp`.

    With `word_starts` (index of each word's first target token, ascending),
    the path may also jump from anywhere inside word j back to the start of
    word i (j - max_back <= i <= j) at a cost of `restart_penalty`: a reader
    restarting a word or a phrase. Frames of attempts that were restarted are
    marked in `abandoned`; `spans` describe the final attempt only.
    """
    T, L = logp.shape[0], len(targets)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = targets
    # skip transition s-2 -> s allowed into a token that differs from the previous token
    skip = np.zeros(S, dtype=bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]

    restarts_on = bool(word_starts) and len(word_starts) > 0 and restart_penalty < np.inf
    if restarts_on:
        ws = np.asarray(word_starts, dtype=np.int64)
        W = len(ws)
        dst = 2 * ws  # blank state before each word
        seg = 2 * ws + 1  # word j's source states: its tokens and the blank after it
        seg_of = np.full(S, -1, dtype=np.int64)
        for j in range(W):
            seg_of[seg[j] : (seg[j + 1] if j + 1 < W else S)] = j
        jsrc = np.zeros((T, W), dtype=np.int32)

    neg = -np.inf
    dp = np.full(S, neg)
    dp[0] = logp[0, ext[0]]
    if S > 1:
        dp[1] = logp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2, 3 restart jump
    idx = np.arange(S)
    for t in range(1, T):
        stay = dp
        prev1 = np.concatenate(([neg], dp[:-1]))
        prev2 = np.where(skip, np.concatenate(([neg, neg], dp[:-2])), neg)
        cand = np.stack([stay, prev1, prev2])
        choice = cand.argmax(0)
        best = cand[choice, idx]
        if restarts_on:
            seg_max = np.maximum.reduceat(dp[1:], seg - 1)  # dp[1:] so offsets are seg-1
            at_max = np.where(dp[1:] == seg_max[seg_of[1:]], idx[1:], S)
            seg_arg = np.minimum.reduceat(at_max, seg - 1)
            jump = np.full(W, neg)
            jarg = np.zeros(W, dtype=np.int64)
            for r in range(min(max_back, W - 1) + 1):  # source word j = i + r
                v = np.full(W, neg)
                v[: W - r] = seg_max[r:]
                better = v > jump
                jump[better] = v[better]
                jarg[better] = seg_arg[r:][better[: W - r]] if r else seg_arg[better]
            jump -= restart_penalty
            take = jump > best[dst]
            best[dst[take]] = jump[take]
            choice[dst[take]] = 3
            jsrc[t] = jarg
        dp = best + logp[t, ext]
        back[t] = choice
    ends = [S - 1, S - 2] if S > 1 else [0]
    s = max(ends, key=lambda k: dp[k])
    score = float(dp[s])
    if not np.isfinite(score):
        raise ValueError(f"audio too short to align {L} phones in {T} frames")
    path = np.empty(T, dtype=np.int64)
    restarts: list[tuple[int, int, int]] = []
    for t in range(T - 1, -1, -1):
        path[t] = s
        c = int(back[t, s])
        if c == 3:
            w = int(np.searchsorted(dst, s))
            src = int(jsrc[t, w])
            restarts.append((t, (src - 1) // 2, w))
            s = src
        else:
            s -= c
    restarts.reverse()
    # A frame is abandoned if the path later returns to an earlier state.
    suffix_min = np.minimum.accumulate(path[::-1])[::-1]
    abandoned = np.zeros(T, dtype=bool)
    abandoned[:-1] = suffix_min[1:] < path[:-1]
    tok_path = np.where(path % 2 == 1, path // 2, -1)
    spans = [(-1, -1)] * L
    for t, k in enumerate(tok_path):
        if k >= 0 and not abandoned[t]:
            a, _ = spans[k]
            spans[k] = (t if a < 0 else a, t)
    return Alignment(score, spans, tok_path, abandoned, restarts)


@dataclass
class Decoded:
    token: str
    frame: int  # first frame of the emission
    logp: float


def greedy_decode(logp: np.ndarray, vocab: dict[str, int], blank: int) -> list[Decoded]:
    inv = {i: t for t, i in vocab.items()}
    best = logp.argmax(1)
    out: list[Decoded] = []
    prev = blank
    for t, k in enumerate(best):
        if k != blank and k != prev:
            out.append(Decoded(inv[int(k)], t, float(logp[t, k])))
        prev = k
    return out


def ctc_loglik(logp: np.ndarray, seqs: list[list[int]], blank: int, chunk: int = 64) -> np.ndarray:
    """Total CTC log-likelihood (sum over all paths) of each target sequence.

    Uses torch's C++ CTC loss for speed; it is only a numeric routine, the
    acoustic model itself stays behind PhonemeRecognizer.
    """
    import torch
    import torch.nn.functional as F

    lp = torch.from_numpy(np.ascontiguousarray(logp, dtype=np.float32))
    T = lp.shape[0]
    out = []
    for i in range(0, len(seqs), chunk):
        part = seqs[i : i + chunk]
        B = len(part)
        targets = torch.tensor([t for s in part for t in s], dtype=torch.long)
        lens = torch.tensor([len(s) for s in part], dtype=torch.long)
        loss = F.ctc_loss(
            lp[:, None, :].expand(T, B, lp.shape[1]), targets, torch.full((B,), T, dtype=torch.long), lens,
            blank=blank, reduction="none", zero_infinity=False,
        )
        out.append(-loss.numpy())
    return np.concatenate(out) if out else np.zeros(0)
