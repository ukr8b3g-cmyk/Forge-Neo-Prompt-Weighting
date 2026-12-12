"""Prompt weighting grammar, independent of a UI or a GPU."""
import math
import re
from bisect import bisect_right
from dataclasses import dataclass

_NUMBER = re.compile(r"[+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")
# Weight-like suffixes that are not supported must not be partly applied.
_WEIGHT_LIKE = re.compile(r"^\s*[-+]?(?:[0-9.]|inf(?:inity)?\b|nan\b)", re.IGNORECASE)
_CANDIDATE = re.compile(r"(?<!\\):\s*[-+]?(?:[0-9.]|inf(?:inity)?\b|nan\b)", re.IGNORECASE)
_MARKUP = re.compile(r"\\[\s\S]|[()\[\]:|]")
_UNSUPPORTED = re.compile(r"[{}`<>]|\b(?:AND|BREAK)\b")
_INFOTEXT = re.compile(r"Steps: *[0-9]+, *Sampler: [^\n]+, *Seed: *-?[0-9]+(?:,|$)")


class Unsupported(ValueError):
    """This input must be left on the native path."""


def has_candidate(text, *, automatic=False):
    if automatic:
        return any(mark[0] in ("(", "[") for mark in _MARKUP.finditer(text))
    return "(" in text and bool(_CANDIDATE.search(text))


@dataclass
class Group:
    start: int
    closing: str
    colon: int = -1
    alternate: bool = False
    nested: bool = False


def parse(text, *, automatic=False):
    """Return the clean prompt and non-overlapping effective weight spans."""
    if _UNSUPPORTED.search(text):
        raise Unsupported("JSON/layout, special tags or prompt editing")
    if not has_candidate(text, automatic=automatic):
        return text, ()
    edits = {}
    groups = []
    for match in _MARKUP.finditer(text):
        char, i = match[0], match.start()
        if char in ("(", "["):
            if char == "[" and not automatic:
                raise Unsupported("square brackets require Automatic emphasis")
            if groups:
                groups[-1].nested = True
            groups.append(Group(i, ")" if char == "(" else "]"))
        elif groups and char == ":":
            groups[-1].colon = i
        elif groups and char == "|":
            groups[-1].alternate = True
        elif char in (")", "]"):
            if not groups or groups[-1].closing != char:
                raise Unsupported("unbalanced emphasis brackets")
            group = groups.pop()
            if char == "]" and (group.colon >= 0 or group.alternate):
                raise Unsupported("prompt schedules and alternates are handled by Forge")
            end = i
            weight = 1.1 if char == ")" else 1 / 1.1
            raw = text[group.colon + 1:i].strip() if group.colon >= 0 else ""
            if char == ")" and _WEIGHT_LIKE.match(raw):
                if not _NUMBER.fullmatch(raw):
                    raise Unsupported("use a finite, non-negative decimal weight such as (cat:1.2)")
                weight = float(raw)
                if not math.isfinite(weight):
                    raise Unsupported("use a finite, non-negative decimal weight such as (cat:1.2)")
                end = group.colon
                if not automatic and (groups or group.nested):
                    raise Unsupported("nested weights require Automatic emphasis")
            elif not automatic:
                continue
            if not text[group.start + 1:end].strip():
                if end != i:
                    raise Unsupported("a weighted group needs a phrase")
                continue
            edits[group.start] = (group.start + 1, weight)
            edits[end] = (i + 1, None)
    if groups:
        raise Unsupported("unbalanced emphasis brackets")
    if not edits:
        return text, ()

    output, spans, factors = [], [], []
    position = size = 0
    for start, (end, weight) in sorted(edits.items()):
        part = text[position:start]
        output.append(part)
        if factors and part.strip():
            effective = factors[-1]
            if spans and spans[-1][1] == size and spans[-1][2] == effective:
                spans[-1] = (spans[-1][0], size + len(part), effective)
            else:
                spans.append((size, size + len(part), effective))
        size += len(part)
        position = end
        if weight is None:
            factors.pop()
        else:
            effective = (factors[-1] if factors else 1.0) * weight
            if not math.isfinite(effective):
                raise Unsupported("combined weight is not finite")
            factors.append(effective)
    output.append(text[position:])
    return "".join(output), tuple(spans)


def prompt_plans(prompts, *, automatic=False, positive_count=None):
    # Some Forge configurations restore the controls while leaving the whole
    # infotext in a textbox. Never read its negative section as positive text.
    for i, raw in enumerate(prompts):
        if "\n" in raw and _INFOTEXT.match(raw.rstrip().rsplit("\n", 1)[-1].lstrip()):
            field = "Negative prompt" if positive_count is not None and i >= positive_count else "Prompt"
            raise Unsupported(f"{field} contains generation info. Keep only the prompt text in each field.")
    if not any(has_candidate(text, automatic=automatic) for text in prompts):
        return {}
    plans = {}
    for i, raw in enumerate(prompts):
        text = raw.strip()
        if text in plans:
            continue
        try:
            if not automatic and any(m[0] in ("[", "]") for m in _MARKUP.finditer(text)):
                raise Unsupported("square brackets require Automatic emphasis")
            plans[text] = parse(text, automatic=automatic)
        except Unsupported as exc:
            if positive_count is None:
                raise
            field = "Positive" if i < positive_count else "Negative"
            raise Unsupported(f"{field} prompt — {exc}") from exc
    return plans


def effective_weight(weight, strength):
    if strength == 1:
        return weight
    result = 1 + (weight - 1) * strength
    if not math.isfinite(result):
        raise Unsupported("effective weight is not finite")
    return max(0.0, result)


def align(text, offsets, spans, body_offset):
    """Refuse BPE tokens crossing a boundary into unrelated non-space text."""
    values = [1.0] * len(offsets)
    marks = tuple((a + body_offset, b + body_offset, w) for a, b, w in spans)
    ends = []
    for lo, hi, _ in marks:
        if not (ends[-1] if ends else 0) <= lo < hi <= len(text):
            raise Unsupported("invalid weight spans")
        ends.append(hi)
    covered = bytearray(len(text))
    # Offsets can repeat or overlap for Japanese tokens. Look up the first
    # non-space character instead of scanning every span for each token.
    for i, offset in enumerate(offsets):
        if (not isinstance(offset, (tuple, list)) or len(offset) != 2
                or not all(isinstance(n, int) for n in offset)):
            raise Unsupported("invalid tokenizer offsets")
        a, b = offset
        if not 0 <= a <= b <= len(text):
            raise Unsupported("invalid tokenizer offsets")
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a == b:
            continue
        j = bisect_right(ends, a)
        while j < len(marks) and marks[j][0] < b:
            lo, hi, weight = marks[j]
            if text[max(a, lo):min(b, hi)].strip():
                if a < lo or b > hi:
                    raise Unsupported("a token crosses a weight boundary, try adding a space")
                values[i] = weight
                covered[a:b] = b"\x01" * (b - a)
                break
            j += 1
    for lo, hi, _ in marks:
        if not text[lo:hi].strip() or any(not covered[i] and not text[i].isspace() for i in range(lo, hi)):
            raise Unsupported("could not align all weighted phrases")
    return values


def pack(text, plan, tokenize, llama_template, fast_tokenizer, images, *, strip_body=False,
         offset_text=None):
    clean, spans = plan
    if not spans:
        return tokenize(text, images), False
    if images:
        raise Unsupported("image tokens are present")
    if strip_body:
        start = len(clean) - len(clean.lstrip())
        end = len(clean.rstrip())
        spans = tuple((max(a, start) - start, min(b, end) - start, weight)
                      for a, b, weight in spans)
        clean = clean[start:end]
    # Reuse the native chat template and token packing. Only change weights,
    # and only if the fast tokenizer gives exactly the same token IDs.
    actual = tokenize(clean, images)
    if (not isinstance(actual, (tuple, list)) or len(actual) != 1
            or not isinstance(actual[0], (tuple, list)) or not actual[0]
            or not all(isinstance(pair, (tuple, list)) and len(pair) == 2
                       and type(pair[0]) is int and type(pair[1]) in (int, float) and pair[1] == 1
                       for pair in actual[0])
            or not getattr(fast_tokenizer, "is_fast", False)):
        raise Unsupported("unsupported tokenizer packing")
    if not isinstance(llama_template, str):
        raise Unsupported("unknown chat template")
    left, hole, right = llama_template.partition("{}")
    if not hole or "{}" in right:
        raise Unsupported("unknown chat template")
    templated = left + clean + right
    body_offset = len(left)
    if offset_text is not None:
        # The native tokenizer removes escapes from literal parentheses before
        # tokenizing. Project the weight ranges onto that same text.
        normalized = offset_text(templated)
        if normalized != templated:
            parts = [offset_text(left)]
            cursor = 0
            position = len(parts[0])
            adjusted = []
            for a, b, weight in spans:
                gap, phrase = offset_text(clean[cursor:a]), offset_text(clean[a:b])
                parts.extend((gap, phrase))
                start = position + len(gap)
                position = start + len(phrase)
                adjusted.append((start, position, weight))
                cursor = b
            if "".join(parts) + offset_text(clean[cursor:] + right) != normalized:
                raise Unsupported("escape crosses a weight boundary")
            templated, body_offset, spans = normalized, 0, adjusted
    try:
        mapped = fast_tokenizer(templated, return_offsets_mapping=True)
        ids, offsets = mapped["input_ids"], mapped["offset_mapping"]
    except (NotImplementedError, TypeError, ValueError, KeyError) as exc:
        raise Unsupported("could not read tokenizer offsets") from exc
    if (not isinstance(ids, (tuple, list)) or not isinstance(offsets, (tuple, list))
            or len(ids) != len(offsets) or not all(type(t) is int for t in ids)
            or list(ids) != [pair[0] for pair in actual[0]]):
        raise Unsupported("token IDs from the native path did not match")
    multipliers = align(templated, offsets, spans, body_offset)
    return [[(t, w) for t, w in zip(ids, multipliers)]], True


def _apply_weights(out, weights, expected_ndim, *, blend):
    """The token axis is -2 for both [B,T,D] and Krea's [B,L,T,D]."""
    import torch

    if (not isinstance(out, torch.Tensor) or not out.is_floating_point()
            or out.ndim not in (3, 4) or out.shape[0] != (2 if blend else 1)
            or not out.numel() or out.shape[-2] != len(weights)
            or (expected_ndim is not None and out.ndim != expected_ndim)):
        raise Unsupported("unexpected conditioning shape")

    dtype = torch.float32 if out.dtype in (torch.float16, torch.bfloat16) else out.dtype
    maximum = torch.finfo(dtype).max
    if any(not 0 <= w <= maximum for w in weights):
        raise Unsupported("weight exceeds conditioning precision")

    # Avoid allocating promoted copies of an entire multi-layer encoding when
    # only a short phrase changes. Never write to a view of a host cache.
    changed = [i for i, w in enumerate(weights) if w != 1]
    if not changed:
        result = out[:1].clone()
    else:
        start, end = changed[0], changed[-1] + 1
        active = out[:1, ..., start:end, :]
        coeff = out.new_tensor(weights[start:end], dtype=dtype).view(-1, 1)
        if blend:
            neutral = out[1:2, ..., start:end, :].to(dtype)
            scaled = neutral + (active.to(dtype) - neutral) * coeff
            scaled = torch.where(coeff == 0, neutral, scaled)
        else:
            scaled = active.to(dtype) * coeff
        block = torch.where(coeff == 1, active, scaled.to(out.dtype))
        if start == 0 and end == len(weights):
            result = block
        else:
            result = out[:1].clone()
            result[..., start:end, :] = block

    # A min/max reduction propagates NaNs and infinities without building
    # a full-sized boolean mask for the 12 Krea layers.
    if not torch.isfinite(torch.stack(torch.aminmax(result))).all():
        raise Unsupported("non-finite conditioning")
    return result


def scale_tokens(out, weights, expected_ndim=None):
    return _apply_weights(out, weights, expected_ndim, blend=False)


def rescale_embeddings(out, weights, expected_ndim=None):
    return _apply_weights(out, weights, expected_ndim, blend=True)
