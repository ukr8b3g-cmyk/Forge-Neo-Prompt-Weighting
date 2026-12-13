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


def startup_label(next_enabled, active, language="English"):
    current = "ON" if active else "OFF"
    next_state = "ON" if next_enabled else "OFF"
    if language == "日本語":
        if next_enabled != _SETTING.active:
            action = "再起動が必要・変更を取り消す"
        else:
            action = "次回から無効にする" if next_enabled else "次回から有効にする"
        return f"現在 {current} ／ 次回起動 {next_state} ／ {action}"
    if next_enabled != _SETTING.active:
        return f"Active: {current} / Next launch: {next_state} / Restart required / Cancel change"
    action = "Disable" if next_enabled else "Enable"
    return f"Active: {current} / Next launch: {next_state} / {action} on next launch"


def toggle_startup(next_enabled, active, language="English"):
    enabled = not next_enabled
    try:
        _SETTING.save(enabled)
    except OSError:
        _LOG.exception("Could not save the prompt weighting setting.")
        gr.Warning("次回起動の設定を保存できませんでした。" if language == "日本語"
                   else "Could not save the startup setting.")
        enabled = _SETTING.read()
    return startup_label(enabled, active, language), enabled


def preview_terms(positive, negative, cfg, automatic, strength=1.0, language="English"):
    from modules.extra_networks import parse_prompt

    # Forge strips extra-network tags from the positive prompt only.
    texts = (parse_prompt(positive or "")[0].strip(), (negative or "").strip())
    japanese = language == "日本語"
    inactive = "CFG 1 では使用しません" if japanese else "Ignored at CFG 1"
    no_terms = "重み付きの語句はありません" if japanese else "No weighted terms"
    try:
        plans = prompt_plans(texts[:1] if cfg == 1 else texts, automatic=automatic is True, positive_count=1)
        strength = weighting_strength(strength)
        rows = []
        for text in texts:
            clean, spans = plans.get(text, ("", ()))
            rows.append("\n".join(f"{clean[a:b].strip()}  ×{effective_weight(weight, strength):.6g}"
                                  for a, b, weight in spans) or no_terms)
    except Unsupported as exc:
        message = f"Forge の標準処理を使用 ― {exc}" if japanese else f"Kept in Forge: {exc}"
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


_HELP_EN = {
    "live": ("Enable weighting and prompt syntax",
             ("<p>The left checkbox applies to the next submission. Queued jobs keep their submitted settings.</p>"
             "<p><code>(blue ribbon:1.2)</code> strengthens the phrase and <code>(blue ribbon:0.8)</code> softens it. "
             "Reference images, Hires.fix, Refiner and active competing weighting extensions take priority.</p>")),
    "automatic": ("Automatic emphasis",
                  ("<p>When enabled, <code>(phrase)</code> uses 1.1 and <code>[phrase]</code> uses about 0.91. "
                  "Nested weights multiply, so <code>((phrase:1.2))</code> uses 1.32. "
                  "Explicit weights still work with automatic emphasis off.</p>")),
    "method": ("Compare the three methods",
               ("<dl><dt>Encoder Blend · MOSS / Krea 2</dt>"
               "<dd>Scales the difference from an empty input. Weight 0 uses the empty-input embedding. "
               "Start with this default if you are unsure.</dd>"
               "<dt>Token Scale · MOSS / Krea 2</dt>"
               "<dd>Multiplies the selected token embeddings directly. Weight 0 zeros those embeddings.</dd>"
               "<dt>V-Scaling · MOSS only</dt>"
               "<dd>Scales the selected text Value projections during image generation. "
               "It leaves Q, K and image Values unscaled. Use one of the other two methods for Krea 2.</dd></dl>"
               "<p>Keep the seed and strength fixed when comparing methods. The visual effect depends on the prompt and seed.</p>")),
    "strength": ("Strength examples",
                 ("<p>Scales how far each weight is from 1. For <code>(phrase:1.2)</code>, strengths 0, 0.5, 1 and 2 "
                 "give weights 1, 1.1, 1.2 and 1.4. At strength 0, recognized weight syntax is removed and the words remain neutral.</p>")),
    "preview": ("Preview and generation info",
                ("<p>Check weighted terms previews the effective weights while preserving your text. "
                "The Negative terms field is unused at CFG 1.</p><p>Read <b>Neo Prompt Weighting</b> in generation info "
                "for the applied method and <b>Neo Prompt Weighting Status</b> for the reason it was skipped.</p>")),
    "startup": ("Next-launch preference",
                ("<p>Active is the present generation checkbox. Next launch is the saved startup default. "
                "Use the orange button to save or cancel that change. Use the left checkbox for a one-time change.</p>")),
}


def bilingual(japanese, english):
    return f'<span lang="ja">{japanese}</span><span lang="en">{english}</span>'


def help_tip(key, label, body):
    """Render a fixed help entry without adding a generation argument."""
    tip_id = f"neo-pw-tip-{key}"
    english_label, english_body = _HELP_EN[key]
    gr.HTML(
        f'<div id="{tip_id}"><div lang="ja"><strong>{label}</strong>{body}</div>'
        f'<div lang="en"><strong>{english_label}</strong>{english_body}</div></div>',
        elem_classes=["neo-pw-help-host"],
    )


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
            live = gr.Checkbox(value=_SETTING.active, label="プロンプトの重み付けを有効にする",
                               elem_id="neo-pw-live")
            live.do_not_save_to_config = True
            with gr.Accordion("プロンプトの重み付け (MOSS / Krea 2)", open=False, elem_id="neo-pw-panel") as panel:
                language = gr.Radio(["日本語", "English"], value="日本語", label="言語 / Language",
                                    elem_id="neo-pw-language")
                language.do_not_save_to_config = True
                gr.HTML(f"<strong>v{VERSION}</strong> · " + bilingual(
                    "<code>(blue ribbon:1.2)</code> で強調、<code>(blue ribbon:0.8)</code> で弱めます。",
                    "Use <code>(blue ribbon:1.2)</code> to strengthen a phrase or "
                    "<code>(blue ribbon:0.8)</code> to soften it."), elem_id="neo-pw-guide")
                help_tip("live", "有効チェックと書き方",
                         "<p>パネル左のチェックは次に送信する生成に使われます。予約済みの生成は送信時の設定を使います。</p>"
                         "<p><code>(blue ribbon:1.2)</code> は青いリボンを強め、"
                         "<code>(blue ribbon:0.8)</code> は弱めます。通常のテキスト生成で使えます。"
                         "参照画像・Hires.fix・Refiner や、他の拡張が重み付けを担当する生成では標準処理が優先されます。</p>")
                automatic = gr.Checkbox(value=False, label="自動強調", elem_id="neo-pw-automatic")
                automatic.do_not_save_to_config = True
                help_tip("automatic", "自動強調",
                         "<p>オンにすると <code>(語句)</code> は1.1倍、<code>[語句]</code> は約0.91倍です。"
                         "入れ子は掛け合わせるため <code>((語句:1.2))</code> は1.32倍です。"
                         "オフでも <code>(語句:1.2)</code> のような明示指定は使えます。</p>")
                method = gr.Dropdown(choices=list(METHODS), value=METHODS[0], label="方式",
                                     elem_id="neo-pw-method")
                help_tip("method", "3方式を比較",
                         "<dl><dt>Encoder Blend · MOSS / Krea 2</dt>"
                         "<dd>空の入力との差を倍率で調整します。重み0で空の入力側に寄ります。迷ったらこの既定の方式から試してください。</dd>"
                         "<dt>Token Scale · MOSS / Krea 2</dt>"
                         "<dd>選んだ語句の埋め込みに直接倍率を掛けます。重み0でその埋め込みをゼロにします。</dd>"
                         "<dt>V-Scaling · MOSS のみ</dt>"
                         "<dd>画像を生成する途中で、Attention が参照する文章側の Value に倍率を掛けます。"
                         "Q／K と画像側の Value には直接掛けません。Krea 2 では上の2方式を選んでください。</dd></dl>"
                         "<p>語句や構図への効き方はシードで変わります。同じシード・強度で方式だけを切り替えると比較できます。</p>")
                strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="重みの強度",
                                     elem_id="neo-pw-strength")
                help_tip("strength", "強度の例",
                         "<p>すべての重みを等倍からどれだけ離すか調節します。"
                         "<code>(語句:1.2)</code> は強度0で1倍、0.5で1.1倍、1で1.2倍、2で1.4倍です。"
                         "強度0では認識した重み構文を除いた本文を等倍で処理します。</p>")
                method.do_not_save_to_config = strength.do_not_save_to_config = True
                prompt_fields = [getattr(self, name, None)
                                 for name in ("txt2img_prompt", "txt2img_neg_prompt", "txt2img_cfg_scale")]
                has_preview = all(field is not None for field in prompt_fields)
                if has_preview:
                    check = gr.Button("重み付きの語句を確認", elem_id="neo-pw-check-terms")
                    help_tip("preview", "正負の確認欄と生成結果",
                             "<p>「重み付きの語句を確認」は今の入力と倍率を確認するボタンです。"
                             "入力文はそのままで、ポジティブとネガティブの欄に検出結果が出ます。"
                             "CFG 1 ではネガティブ欄を使いません。</p>"
                             "<p>実際の適用方式は生成情報の <b>Neo Prompt Weighting</b>、"
                             "スキップの理由は <b>Neo Prompt Weighting Status</b> で確認できます。</p>")
                    with gr.Row(elem_id="neo-pw-terms"):
                        positive = gr.Textbox(label="ポジティブの語句", elem_id="neo-pw-positive-terms",
                                              interactive=False, lines=2, min_width=190)
                        negative = gr.Textbox(label="ネガティブの語句", elem_id="neo-pw-negative-terms",
                                              interactive=False, lines=2, min_width=190)
                    check.click(fn=preview_terms, inputs=[*prompt_fields, automatic, strength, language],
                                outputs=[positive, negative],
                                queue=False, api_name=False, show_progress="hidden")
                pending = gr.State(_SETTING.read)
                button = gr.Button(value=lambda: startup_label(_SETTING.read(), _SETTING.active, "日本語"),
                                   variant="primary", elem_id="neo-pw-startup-button")
                button.do_not_save_to_config = True
                help_tip("startup", "次回起動の設定",
                         "<p>「現在」は生成用チェック、「次回起動」は次回起動時の初期値です。"
                         "オレンジのボタンで初期値を保存し、「変更を取り消す」で取り消せます。"
                         "今回だけ切り替える場合はパネル左のチェックを使います。</p>")
        def localize(selected, next_enabled, enabled):
            translated = selected == "日本語"
            labels = ("プロンプトの重み付け", "プロンプトの重み付けを有効にする", "自動強調", "方式", "重みの強度") if translated else (
                "Prompt Weighting", "Enable prompt weighting for generation", "Automatic emphasis", "Method", "Weight Strength")
            heading, *fields = labels
            updates = [gr.update(label=f"{heading} (MOSS / Krea 2)"),
                       *(gr.update(label=label) for label in fields),
                       startup_label(next_enabled, enabled, selected)]
            if has_preview:
                updates.extend([gr.update(value="重み付きの語句を確認" if translated else "Check weighted terms"),
                                gr.update(label="ポジティブの語句" if translated else "Positive terms"),
                                gr.update(label="ネガティブの語句" if translated else "Negative terms")])
            return updates

        localized_controls = [panel, live, automatic, method, strength, button]
        if has_preview:
            localized_controls.extend([check, positive, negative])
        language.change(fn=localize, inputs=[language, pending, live], outputs=localized_controls,
                        queue=False, api_name=False, show_progress="hidden")
        live.change(fn=startup_label, inputs=[pending, live, language], outputs=button,
                   queue=False, api_name=False, show_progress="hidden")
        button.click(fn=toggle_startup, inputs=[pending, live, language], outputs=[button, pending],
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
