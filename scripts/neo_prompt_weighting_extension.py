"""Forge Neo entry point. The saved setting supplies the initial checkbox value."""
import logging
import re
from pathlib import Path

import gradio as gr
from modules import scripts, shared
from modules.paths_internal import data_path, script_path
from modules.processing import StableDiffusionProcessingTxt2Img

from neo_prompt_weighting import VERSION
from neo_prompt_weighting.adapter import (
    METHODS,
    clear_result,
    condition,
    set_status,
    settings_from_infotext,
    weighting_strength,
)
from neo_prompt_weighting.settings import StartupSetting
from neo_prompt_weighting.weights import Unsupported, effective_weight, prompt_plans

_LOG = logging.getLogger("neo_prompt_weighting")
# Script hot reload must not silently change the boot state.
_STATE_KEY = "_neo_prompt_weighting_startup_v1"
if not hasattr(shared, _STATE_KEY):
    setattr(shared, _STATE_KEY, StartupSetting(Path(data_path) / "neo-prompt-weighting.json"))
_SETTING = getattr(shared, _STATE_KEY)


def startup_label(next_enabled, active):
    current = "ON" if active else "OFF"
    next_state = "ON" if next_enabled else "OFF"
    if next_enabled != _SETTING.active:
        return f"Active: {current} / Next launch: {next_state} / Restart required / Cancel change"
    action = "Disable" if next_enabled else "Enable"
    return f"Active: {current} / Next launch: {next_state} / {action} on next launch"


def toggle_startup(next_enabled, active):
    enabled = not next_enabled
    try:
        _SETTING.save(enabled)
    except OSError:
        _LOG.exception("Could not save the prompt weighting setting.")
        gr.Warning("Could not save the startup setting.")
        enabled = _SETTING.read()
    return startup_label(enabled, active), enabled


def preview_terms(positive, negative, cfg, automatic, strength=1.0):
    from modules.extra_networks import parse_prompt

    # Forge strips extra-network tags from the positive prompt only.
    texts = (parse_prompt(positive or "")[0].strip(), (negative or "").strip())
    inactive = "Ignored at CFG 1"
    try:
        plans = prompt_plans(texts[:1] if cfg == 1 else texts, automatic=automatic is True, positive_count=1)
        strength = weighting_strength(strength)
        rows = []
        for text in texts:
            clean, spans = plans.get(text, ("", ()))
            rows.append("\n".join(f"{clean[a:b].strip()}  ×{effective_weight(weight, strength):.6g}"
                                  for a, b, weight in spans) or "No weighted terms")
    except Unsupported as exc:
        message = f"Kept in Forge: {exc}"
        return message, inactive if cfg == 1 else message
    return rows[0], inactive if cfg == 1 else rows[1]


def active_scripts(p):
    return getattr(getattr(p, "scripts", None), "alwayson_scripts", ())


def negative_owners(p, opts):
    """Read the hako-mikan contract without importing or calling its script."""
    prompts = (*getattr(p, "prompts", ()), *getattr(p, "negative_prompts", ()))
    detected = []
    for script in active_scripts(p):
        callback = getattr(script, "process_batch", None)
        symbols = getattr(callback, "__globals__", {})
        if symbols.get("OPT_HIDE") != "negpip_hide" or symbols.get("OPT_ACT") != "negpip_active":
            continue
        pattern = symbols.get("minusgetter")
        if not isinstance(pattern, (str, re.Pattern)):
            continue
        if getattr(opts, "negpip_hide", False):
            enabled = getattr(opts, "negpip_active", False)
        else:
            args = p.script_args[script.args_from:script.args_to]
            enabled = args and args[0] is True
        if enabled and any(re.search(pattern, prompt) for prompt in prompts):
            detected.append(script)
    return detected


def conflict_reason(p):
    previous = getattr(p, "_neo_pw_before_batch", None)
    if previous:
        owners, prompts, negative_prompts, infotext = previous
        if owners and (tuple(p.prompts) != prompts or tuple(p.negative_prompts) != negative_prompts
                       or any(getattr(script, "active", False) for script in owners)):
            return "Standby — NegPiP negative weighting active"
        current = tuple(p.extra_generation_params.get(key) for key in _NEGPIP_KEYS)
        if any(new and new != old for old, new in zip(infotext, current)):
            return "Standby — NegPiP active"
    for script in active_scripts(p):
        # The weight-capable fork resets active in process_batch. Its V-Scaling
        # checkbox controls only an optional addition to the basic weighting.
        callback = getattr(script, "process_batch", None)
        symbols = getattr(callback, "__globals__", {})
        if (getattr(script, "active", False)
                and ((getattr(script, "is_moss", False) or getattr(script, "is_krea2", False))
                     and "any_weighted" in symbols)):
            return "Standby — NegPiP active"
    return None


_NEGPIP_KEYS = ("NegPiP", "NegPiP Active", "NegPiP V-Scaling")


def clear_owned_wrapper(p):
    for token, name in (("_neo_pw_setup", "setup_conds"), ("_neo_pw_sample", "sample")):
        owned = vars(p).pop(token, None)
        if owned is not None and vars(p).get(name) is owned:
            delattr(p, name)


class NeoPromptWeighting(scripts.Script):
    def title(self):
        return "Neo Prompt Weighting (MOSS / Krea 2)"

    def show(self, is_img2img):
        return not is_img2img and scripts.AlwaysVisible

    def after_component(self, component, **kwargs):
        elem_id = kwargs.get("elem_id")
        if elem_id in ("txt2img_prompt", "txt2img_neg_prompt", "txt2img_cfg_scale"):
            setattr(self, elem_id, component)

    def ui(self, is_img2img):
        with gr.Column(elem_classes=["neo-pw-section"], min_width=0):
            live = gr.Checkbox(value=_SETTING.active, label="Enable prompt weighting for generation",
                               elem_id="neo-pw-live")
            live.do_not_save_to_config = True
            with gr.Accordion("Prompt Weighting (MOSS / Krea 2)", open=False, elem_id="neo-pw-panel"):
                gr.Markdown(f"**v{VERSION}**  ·  Write `(blue ribbon:1.2)` to strengthen a phrase "
                            "or `(blue ribbon:0.8)` to soften it.", elem_id="neo-pw-guide")
                automatic = gr.Checkbox(value=False, label="Automatic emphasis", elem_id="neo-pw-automatic",
                                        info="Also interpret (phrase) as ×1.1 and [phrase] as ÷1.1.")
                automatic.do_not_save_to_config = True
                method = gr.Dropdown(choices=list(METHODS), value=METHODS[0], label="Method",
                                     info="Encoder Blend and Token Scale work with both models. V-Scaling is MOSS only.",
                                     elem_id="neo-pw-method")
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Weight Strength",
                                     info="0 is neutral. 1 uses each prompt weight as written.",
                                     elem_id="neo-pw-strength")
                method.do_not_save_to_config = strength.do_not_save_to_config = True
                prompt_fields = [getattr(self, name, None)
                                 for name in ("txt2img_prompt", "txt2img_neg_prompt", "txt2img_cfg_scale")]
                if all(field is not None for field in prompt_fields):
                    check = gr.Button("Check weighted terms", elem_id="neo-pw-check-terms")
                    with gr.Row(elem_id="neo-pw-terms"):
                        positive = gr.Textbox(label="Positive terms", elem_id="neo-pw-positive-terms",
                                              interactive=False, lines=2, min_width=190)
                        negative = gr.Textbox(label="Negative terms", elem_id="neo-pw-negative-terms",
                                              interactive=False, lines=2, min_width=190)
                    gr.Markdown("Preview only. Check the image’s generation info for the applied method "
                                "or the reason weighting was skipped.", elem_id="neo-pw-preview-note")
                    check.click(fn=preview_terms, inputs=[*prompt_fields, automatic, strength],
                                outputs=[positive, negative],
                                queue=False, api_name=False, show_progress="hidden")
                pending = gr.State(_SETTING.read)
                button = gr.Button(value=lambda: startup_label(_SETTING.read(), _SETTING.active),
                                   variant="primary", elem_id="neo-pw-startup-button")
                button.do_not_save_to_config = True
        live.change(fn=startup_label, inputs=[pending, live], outputs=button,
                   queue=False, api_name=False, show_progress="hidden")
        button.click(fn=toggle_startup, inputs=[pending, live], outputs=[button, pending],
                     queue=False, api_name=False, show_progress="hidden")
        controls = [live, automatic, method, strength]
        self.infotext_fields = [(field, lambda params, i=i: settings_from_infotext(params)[i])
                                for i, field in enumerate(controls)]
        return controls

    def before_process_batch(self, p, enabled=None, *args, **kwargs):
        if type(p) is not StableDiffusionProcessingTxt2Img:
            return
        vars(p).pop("_neo_pw_before_batch", None)
        clear_owned_wrapper(p)
        clear_result(p)
        if not (enabled is True or (enabled is None and _SETTING.active)):
            return
        owners = negative_owners(p, shared.opts)
        p._neo_pw_before_batch = (
            owners, tuple(p.prompts) if owners else (), tuple(p.negative_prompts) if owners else (),
            tuple(p.extra_generation_params.get(key) for key in _NEGPIP_KEYS),
        )

    def process_batch(self, p, enabled=None, automatic=False, method="Encoder Blend", strength=1.0, *args, **kwargs):
        if enabled is None:
            enabled = _SETTING.active
        if enabled is not True or type(p) is not StableDiffusionProcessingTxt2Img:
            return
        # Install on this job only. Leave another script's wrapper in place.
        if "setup_conds" in vars(p):
            clear_result(p)
            set_status(p, conflict_reason(p) or "Standby — conditioning already in use", warn=True)
            return
        native = p.setup_conds

        def run():
            if vars(p).get("setup_conds") is not run:
                clear_result(p)
                set_status(p, conflict_reason(p) or "Standby — conditioning already in use", warn=True)
                return native()
            del p.setup_conds
            vars(p).pop("_neo_pw_setup", None)
            from backend.args import dynamic_args
            from backend.memory_management import intermediate_device
            from backend.text_processing._comfy import (
                escape_important,
                gen_empty_tokens,
                unescape_important,
            )

            return condition(p, native, opts=shared.opts, dynamic_args=dynamic_args,
                             conflict=lambda: conflict_reason(p), intermediate_device=intermediate_device,
                             empty_tokens=gen_empty_tokens, forge_root=script_path,
                             offset_text=lambda text: unescape_important(escape_important(text)),
                             automatic=automatic is True, method=method, strength=strength)

        p._neo_pw_setup = run
        p.setup_conds = run

    def process_before_every_sampling(self, p, *args, **kwargs):
        scope = getattr(p, "_neo_pw_values", None)
        if scope is not None:
            values, cleanup = scope
            values.install(p, cleanup)

    def postprocess(self, p, processed, *args):
        clear_owned_wrapper(p)
        vars(p).pop("_neo_pw_before_batch", None)
