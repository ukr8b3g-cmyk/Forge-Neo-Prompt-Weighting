"""Temporary adapters for Forge's conditioning and sampling paths."""
import logging
import math
import sys
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

from .moss_values import MossValues
from .weights import (
    Unsupported,
    effective_weight,
    has_candidate,
    pack,
    parse,
    prompt_plans,
    rescale_embeddings,
    scale_tokens,
)

_LOG = logging.getLogger("neo_prompt_weighting")
INFO_KEY = "Neo Prompt Weighting"
STATUS_KEY = "Neo Prompt Weighting Status"
AUTOMATIC_KEY = "Neo Prompt Weighting Automatic Emphasis"
METHOD_KEY = "Neo Prompt Weighting Method"
STRENGTH_KEY = "Neo Prompt Weighting Strength"
METHODS = ("Encoder Blend", "Token Scale", "V-Scaling")
METHOD_LABELS = {"Encoder Blend": "Encoder blend v1", "Token Scale": "Token Scale v1", "V-Scaling": "V-Scaling v1"}
_NATIVE = {
    ("backend.diffusion_engine.moss_image", "MOSSImage"):
        ("backend.text_processing.moss_image_engine", "Qwen359BEngine", "MOSS-Image"),
    ("backend.diffusion_engine.krea", "Krea2"):
        ("backend.text_processing.krea2_engine", "Qwen3VL4BEngine", "Krea 2"),
}


def identity(obj):
    t = type(obj)
    return t.__module__, t.__name__


@contextmanager
def override(obj, name, value):
    # Restore the descriptor lookup, not a saved bound method on the instance.
    present = name in vars(obj)
    previous = vars(obj).get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        # A later owner may have replaced or removed this method during setup.
        if vars(obj).get(name) is value:
            if present:
                setattr(obj, name, previous)
            else:
                delattr(obj, name)


def set_status(p, status, *, warn=False):
    p.extra_generation_params[STATUS_KEY] = status
    if not warn:
        return
    seen = vars(p).setdefault("_neo_pw_notices", set())
    if status not in seen:
        seen.add(status)
        _LOG.warning("Prompt weighting not applied: %s", status)


def owns_native_method(obj, name):
    if name in vars(obj):
        return False
    method = getattr(obj, name, None)
    if not callable(method):
        return False
    source = getattr(sys.modules.get(type(obj).__module__), "__file__", None)
    if source is None:
        return True
    code = getattr(method, "__code__", None)
    if code is not None and Path(code.co_filename) == Path(source):
        return True
    if name != "get_learned_conditioning":
        return False
    # PyTorch 2.15 rebuilds the wrapper code to label its stack frame.
    # Compare the code and its source, and require a Forge-defined inner function.
    from torch import inference_mode

    probe = inference_mode()(lambda: None).__code__
    wrapped = getattr(method, "__wrapped__", None)
    wrapped_code = getattr(wrapped, "__code__", None)
    return (code == probe and code.co_filename == probe.co_filename
            and wrapped_code is not None and Path(wrapped_code.co_filename) == Path(source))


def select_engine(model, opts, dynamic_args):
    spec = _NATIVE.get(identity(model))
    if spec is None:
        return None
    engine = getattr(model, "text_processing_engine_qwen", None)
    if identity(engine) != spec[:2]:
        raise Unsupported("unknown native text engine")
    ref_setting = (getattr(opts, "moss_do_reference", None) != "Disable" if spec[2] == "MOSS-Image"
                   else getattr(opts, "krea2_do_reference", None) is not False)
    if ref_setting or getattr(dynamic_args, "is_referencing", False):
        raise Unsupported("reference mode is enabled")
    encoder = getattr(engine, "text_encoder", None)
    if identity(encoder) != ("backend.text_processing._comfy", "SDClipModel"):
        raise Unsupported("unknown native encoder")
    checks = ((engine, "_tokenize_with_weights"), (encoder, "encode_token_weights"),
              (encoder, "forward"), (model, "get_learned_conditioning"))
    if any(not owns_native_method(obj, key) for obj, key in checks):
        raise Unsupported("another extension owns the conditioning path")
    return engine, encoder, spec[2]


@lru_cache(maxsize=2)
def local_offset_tokenizer(root, family):
    # The 2.33.1 loader explicitly uses slow Qwen2Tokenizer for both families.
    # A local fast companion is only a source of offsets, never of unchecked IDs.
    from transformers import Qwen2TokenizerFast

    directory = {"MOSS-Image": ("OpenMOSS-Team", "MOSS-Image-SFT"),
                 "Krea 2": ("krea", "Krea-2-Raw")}[family]
    path = Path(root).joinpath("backend", "huggingface", *directory, "tokenizer")
    return Qwen2TokenizerFast.from_pretrained(str(path), local_files_only=True)


def restore_attributes(obj, previous):
    for name, value in previous.items():
        if value is _MISSING:
            vars(obj).pop(name, None)
        else:
            setattr(obj, name, value)


def restore_mapping(mapping, previous):
    mapping.clear()
    mapping.update(previous)


_MISSING = object()


def weighting_strength(strength):
    try:
        value = float(strength)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Unsupported("invalid weight strength") from exc
    if not math.isfinite(value) or not 0 <= value <= 2:
        raise Unsupported("weight strength must be between 0 and 2")
    return value


def settings_from_infotext(params):
    """Restore a recognized successful run, or leave all four current controls alone."""
    skip = (None,) * 4
    info = params.get(INFO_KEY)
    if not isinstance(info, str) or params.get(STATUS_KEY):
        return skip
    family, _, label = info.partition(" / ")
    if family not in ("MOSS-Image", "Krea 2"):
        return skip
    if label == "explicit 1.0":
        # Older neutral generations omitted the selected method.
        method = params.get(METHOD_KEY, METHODS[0])
    else:
        method = next((key for key, value in METHOD_LABELS.items() if label == value), None)
    if (method not in METHODS or params.get(METHOD_KEY, method) != method
            or (family == "Krea 2" and method == "V-Scaling")):
        return skip
    auto = str(params.get(AUTOMATIC_KEY, False)).casefold()
    if auto not in ("true", "false"):
        return skip
    try:
        strength = weighting_strength(params.get(STRENGTH_KEY, 1.0))
    except Unsupported:
        return skip
    return True, auto == "true", method, strength


def clear_result(p):
    for key in (INFO_KEY, STATUS_KEY, AUTOMATIC_KEY, STRENGTH_KEY, METHOD_KEY):
        p.extra_generation_params.pop(key, None)


def condition(p, native, *, opts, dynamic_args, conflict, intermediate_device, empty_tokens,
              forge_root=None, offset_text=None, automatic=False, method="Encoder Blend", strength=1.0):
    clear_result(p)
    reason = conflict()
    if reason:
        set_status(p, reason, warn=True)
        return native()
    prompts = list(p.prompts) + (list(p.negative_prompts) if p.cfg_scale != 1 else [])
    try:
        plans = prompt_plans(prompts, automatic=automatic, positive_count=len(p.prompts))
        expected = {text for text, (_, spans) in plans.items() if spans}
        if not expected:
            set_status(p, "No weighted terms")
            return native()
        if getattr(p, "enable_hr", False) or getattr(p, "refiner_checkpoint_info", None) is not None:
            raise Unsupported("Hires.fix or Refiner is enabled")
        selected = select_engine(p.sd_model, opts, dynamic_args)
        if selected is None:
            set_status(p, "Unsupported model")
            return native()
        strength = weighting_strength(strength)
        if method not in METHODS:
            raise Unsupported("unknown weighting method")
        if method == "V-Scaling" and selected[2] != "MOSS-Image":
            raise Unsupported("V-Scaling requires MOSS-Image. Choose Encoder Blend or Token Scale for Krea 2.")
        if strength != 1:
            plans = {text: (clean, tuple((a, b, effective_weight(weight, strength)) for a, b, weight in spans))
                     for text, (clean, spans) in plans.items()}
    except Unsupported as exc:
        set_status(p, str(exc), warn=True)
        return native()

    engine, encoder, family = selected
    try:
        tokenizer = engine.tokenizer.tokenizer
        if not getattr(tokenizer, "is_fast", False):
            if forge_root is None:
                raise Unsupported("local tokenizer assets unavailable")
            tokenizer = local_offset_tokenizer(forge_root, family)
            if not getattr(tokenizer, "is_fast", False):
                raise Unsupported("could not obtain tokenizer offsets")
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        set_status(p, "Native fallback — offset tokenizer unavailable", warn=True)
        return native()
    original_pack, original_encode = engine._tokenize_with_weights, encoder.encode_token_weights
    expected_ndim = 4 if family == "Krea 2" else 3
    applied = False
    matched = set()
    values = None

    def report_applied(label=METHOD_LABELS[method]):
        p.extra_generation_params[INFO_KEY] = f"{family} / {label}"
        p.extra_generation_params[STRENGTH_KEY] = strength
        if label == "explicit 1.0":
            p.extra_generation_params[METHOD_KEY] = method
        if automatic:
            p.extra_generation_params[AUTOMATIC_KEY] = True

    def report_fallback(status):
        clear_result(p)
        set_status(p, status, warn=True)

    def scoped_pack(text, images):
        key = text.strip()
        if key not in prepared:
            if has_candidate(text, automatic=automatic) and parse(text, automatic=automatic)[1]:
                raise Unsupported("native prompt differs from the validated input")
            return original_pack(text, images)
        if images:
            raise Unsupported("image tokens are present")
        return prepared[key]

    def scoped_encode(pairs):
        nonlocal applied
        key = prepared_keys.get(id(pairs))
        if key is None:
            return original_encode(pairs)
        matched.add(key)
        ids, weights = zip(*pairs[0])
        weighted = any(weight != 1 for weight in weights)
        if values is not None:
            encoded = original_encode([[(token, 1.0) for token in ids]] if weighted else pairs)
            return values.remember(encoded, weights if weighted else None)
        if not weighted:
            return original_encode(pairs)
        if method == "Token Scale":
            encoded = original_encode([[(token, 1.0) for token in ids]])
            if not isinstance(encoded, (tuple, list)) or not encoded:
                raise Unsupported("unexpected conditioning output")
            applied = True
            return (scale_tokens(encoded[0], weights, expected_ndim), *encoded[1:])
        neutral = empty_tokens(encoder.special_tokens, len(ids))
        out = encoder.forward([list(ids), neutral])
        if not isinstance(out, (tuple, list)) or not out:
            raise Unsupported("unexpected conditioning output")
        result = rescale_embeddings(out[0], weights, expected_ndim).to(device=intermediate_device())
        applied = True
        # Both pinned native consumers use only slot [0].
        return result, None

    try:
        prepared = {}
        positives = {text.strip() for text in p.prompts}
        for text in plans:
            if text not in expected:
                continue
            try:
                prepared[text] = pack(text, plans[text], original_pack,
                                      getattr(engine, "llama_template", None), tokenizer, (),
                                      strip_body=True, offset_text=offset_text)[0]
            except Unsupported as exc:
                field = "Positive" if text in positives else "Negative"
                raise Unsupported(f"{field} prompt — {exc}") from exc
        prepared_keys = {id(pairs): text for text, pairs in prepared.items()}
        if method == "V-Scaling" and any(weight != 1 for pairs in prepared.values() for _, weight in pairs[0]):
            if "sample" in vars(p) or not callable(getattr(p, "sample", None)):
                raise Unsupported("another extension owns the sampling path")
            values = MossValues(getattr(getattr(p.sd_model, "forge_objects", None), "unet", None))
        with ExitStack() as rollback, ExitStack() as temporary:
            state = {name: vars(p).get(name, _MISSING)
                     for name in ("c", "uc", "hr_c", "hr_uc", "step_multiplier", "firstpass_steps")}
            rollback.callback(restore_attributes, p, state)
            for info in (p.extra_generation_params, getattr(p.sd_model, "extra_generation_params", None),
                         getattr(dynamic_args, "last_extra_generation_params", None)):
                if info is not None:
                    rollback.callback(restore_mapping, info, info.copy())
            temporary.enter_context(override(engine, "_tokenize_with_weights", scoped_pack))
            temporary.enter_context(override(encoder, "encode_token_weights", scoped_encode))
            temporary.enter_context(override(p, "cached_c", [None, None, None]))
            temporary.enter_context(override(p, "cached_uc", [None, None, None]))
            result = native()
            if matched != expected:
                raise Unsupported("not all weighted prompts were processed")
            if values is not None:
                values.bind(p)
            rollback.pop_all()
    except Unsupported as exc:
        set_status(p, f"Native fallback — {exc}", warn=True)
    else:
        if values is not None:
            values.prepare_sampling(p, report_applied, report_fallback)
        else:
            report_applied(METHOD_LABELS[method] if applied else "explicit 1.0")
        return result
    return native()
