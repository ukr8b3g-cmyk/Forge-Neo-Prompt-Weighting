import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from functools import wraps
from unittest.mock import patch

from neo_prompt_weighting.adapter import (
    AUTOMATIC_KEY,
    INFO_KEY,
    STATUS_KEY,
    STRENGTH_KEY,
    condition,
    owns_native_method,
)
from neo_prompt_weighting.moss_values import MossValues
from neo_prompt_weighting.settings import StartupSetting
from neo_prompt_weighting.weights import (
    Unsupported,
    align,
    pack,
    parse,
    prompt_plans,
    rescale_embeddings,
)

try:
    import torch
except ImportError:
    torch = None


class CharTokenizer:
    is_fast = True
    def __call__(self, text, return_offsets_mapping=False):
        return {"input_ids": list(map(ord, text)),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Grammar(unittest.TestCase):
    def test_unparsed_infotext_does_not_merge_the_two_prompts(self):
        info = "a (cat:1.2)\r\nNegative prompt: (blur:0.8)\r\nSteps: 8, Sampler: DPM++ SDE, Seed: 42, Size: 640x640\n"
        for prompts, field in (([info, ""], "Prompt"), (["cat", info], "Negative prompt")):
            with self.assertRaisesRegex(Unsupported, field + " contains generation info"):
                prompt_plans(prompts, positive_count=1)
        text = "a (cat:1.2)\nSteps: 8, in the garden"
        self.assertIn(text, prompt_plans([text]))

    def test_native_tokens_must_be_unweighted_integer_id_pairs(self):
        for token in [(97, 0.5), (97, 1., 3), (97., 1.), (97, True), (97, None)]:
            with self.subTest(token=token), self.assertRaisesRegex(Unsupported, "tokenizer packing"):
                pack("(a:1.2)", parse("(a:1.2)"), lambda *_, t=token: [[t]], "{}", CharTokenizer(), [])

    def test_plain_and_explicit(self):
        self.assertEqual(parse("kawaii (cute)"), ("kawaii (cute)", ()))
        self.assertEqual(parse("a (猫:1.2) and (hat:0.8)"),
                         ("a 猫 and hat", ((2, 3, 1.2), (8, 11, 0.8))))
        self.assertEqual(parse(r"\(cute:1.2\)"), (r"\(cute:1.2\)", ()))

    def test_unsafe_scope(self):
        for text in ['{"caption":"(cat:1.2)"}', '([a|b]:1.2)', '((a:1.2))',
                     '(a:-1)', '(a:NaN)', '(a:Inf)', '(a:Infinity)', '(a:1.2',
                     '<lora:a:1> (cat:1.2)', '(cat:1.2) AND dog']:
            with self.subTest(text=text), self.assertRaises(Unsupported):
                parse(text)

    def test_automatic_is_opt_in_and_composes_nested_ranges(self):
        self.assertEqual(prompt_plans(["she wears (a (red) [hat])"]), {})
        text, spans = parse("a (red [hat] coat:2) and ((猫:1.2))", automatic=True)
        self.assertEqual(text, "a red hat coat and 猫")
        self.assertEqual([text[a:b].strip() for a, b, _ in spans], ["red", "hat", "coat", "猫"])
        for (_, _, actual), expected in zip(spans, (2.0, 2 / 1.1, 2.0, 1.32), strict=True):
            self.assertAlmostEqual(actual, expected)
        text, spans = parse(r"naruto \(series\), ((cute)) [blur]", automatic=True)
        self.assertEqual(text, r"naruto \(series\), cute blur")
        self.assertEqual([text[a:b] for a, b, _ in spans], ["cute", "blur"])
        self.assertAlmostEqual(spans[0][2], 1.21)
        self.assertAlmostEqual(spans[1][2], 1 / 1.1)

    def test_large_and_zero_finite_decimal_and_native_syntax(self):
        self.assertEqual(parse("(distant:0) (sharp:2.5) (faint:0.01)"),
                         ("distant sharp faint", ((0, 7, 0.0), (8, 13, 2.5), (14, 19, 0.01))))
        for text in ("[a:b:0.5] (cat)", "[a|b] (cat)", "(cat) BREAK dog", "(cat) AND dog",
                     '{"caption":"(cat)"}', "(cat:-.5)", "(cat:1e308)", f"(cat:{'9' * 310})"):
            with self.subTest(text=text), self.assertRaises(Unsupported):
                prompt_plans(["(sky:1.2)", text], automatic=True)

    def test_offsets(self):
        self.assertEqual(align(" cat", [(0, 4)], ((1, 4, 1.2),), 0), [1.2])
        self.assertEqual(align("猫", [(0, 1), (0, 1)], ((0, 1, .8),), 0), [.8, .8])
        with self.assertRaises(Unsupported):
            align("catlike", [(0, 7)], ((0, 3, 1.2),), 0)

    def test_coverage_and_repeated_offsets(self):
        for offsets in ([(0, 1)], [(0, 1), (2, 3)], [(0, 3), None], [(-1, 2)], [(0, 1.5)]):
            with self.subTest(offsets=offsets), self.assertRaises(Unsupported):
                align("cat", offsets, ((0, 3, 1.2),), 0)
        self.assertEqual(align("猫 犬", [(2, 3), (0, 1), (0, 1)], ((0, 3, 2),), 0), [2, 2, 2])
        with self.assertRaises(Unsupported):
            align("猫犬", [(0, 2)], ((0, 1, 2), (1, 2, 0)), 0)

    def test_diagnostics_and_escaped_literal(self):
        text, spans = parse(r"(hero \(series\):1.2)")
        self.assertEqual(text, r"hero \(series\)")
        self.assertEqual(spans, ((0, len(text), 1.2),))
        with self.assertRaisesRegex(Unsupported, "Negative prompt.*cat:1.2"):
            prompt_plans(["(hat:1.4)", "(x:1..5)"], positive_count=1)
        with self.assertRaisesRegex(Unsupported, "Positive prompt"):
            prompt_plans(["((hat:1.4))", "plain"], positive_count=1)

    def test_token_identity_and_template(self):
        tk = CharTokenizer()
        def native(text, images):
            return [[(ord(c), 1.) for c in "AB" + text + "CD"]]
        result, changed = pack("(cat:1.2)", parse("(cat:1.2)"), native, "AB{}CD", tk, [])
        self.assertTrue(changed)
        self.assertEqual(result[0], list(zip(map(ord, "ABcatCD"), [1, 1, 1.2, 1.2, 1.2, 1, 1])))
        with self.assertRaises(Unsupported):
            pack("(cat:1.2)", parse("(cat:1.2)"), native, "AB{}XX", tk, [])
        with self.assertRaisesRegex(Unsupported, "image tokens"):
            pack("(cat:1.2)", parse("(cat:1.2)"), native, "AB{}CD", tk, [object()])


class Settings(unittest.TestCase):
    def test_restart_only_and_corrupt_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "config.json"
            initial = StartupSetting(path)
            self.assertFalse(initial.active)
            initial.save(True)
            self.assertFalse(initial.active)
            self.assertTrue(StartupSetting(path).active)
            path.write_text('{"enabled":"true"}')
            self.assertFalse(StartupSetting(path).active)


class BrowserEntry(unittest.TestCase):
    def test_script_input_and_startup_setting_are_independent(self):
        with tempfile.TemporaryDirectory() as d:
            class Base:
                def __init__(self):
                    self.extra_generation_params = {}

                def setup_conds(self):
                    return "native"
            class Block:
                def __init__(self, *args, **kwargs):
                    self.kwargs = kwargs
                def __enter__(self):
                    return self
                def __exit__(self, *args):
                    pass
                def click(self, **kwargs):
                    self.event = kwargs
                def change(self, **kwargs):
                    self.event = kwargs
            ScriptHost = types.SimpleNamespace(Script=Base, AlwaysVisible=object())
            shared = types.SimpleNamespace(opts=types.SimpleNamespace())
            mocks = {
                "gradio": types.SimpleNamespace(Accordion=Block, Button=Block, State=Block,
                                                 Checkbox=Block, Column=Block, Textbox=Block, Dropdown=Block,
                                                 Slider=Block, Row=Block, Markdown=Block, HTML=Block, Radio=Block),
                "modules": types.SimpleNamespace(scripts=ScriptHost, shared=shared, extensions=None),
                "modules.paths_internal": types.SimpleNamespace(data_path=d, script_path=d),
                "modules.processing": types.SimpleNamespace(StableDiffusionProcessingTxt2Img=Base),
                "backend.args": types.SimpleNamespace(dynamic_args=None),
                "backend.memory_management": types.SimpleNamespace(intermediate_device=None),
                "backend.text_processing._comfy": types.SimpleNamespace(
                    gen_empty_tokens=None, escape_important=None, unescape_important=None
                ),
            }
            path = pathlib.Path(__file__).resolve().parents[1] / "scripts/neo_prompt_weighting_extension.py"
            spec = importlib.util.spec_from_file_location("entry", path)
            with patch.dict(sys.modules, mocks):
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                instance = module.NeoPromptWeighting()
                prompt_fields = [Block(), Block(), Block()]
                for field, element in zip(prompt_fields, ("txt2img_prompt", "txt2img_neg_prompt", "txt2img_cfg_scale")):
                    instance.after_component(field, elem_id=element)
                live, automatic, method, strength = instance.ui(False)
                self.assertFalse(live.kwargs["value"])
                self.assertTrue(live.do_not_save_to_config)
                self.assertFalse(automatic.kwargs["value"])
                self.assertTrue(automatic.do_not_save_to_config)
                self.assertEqual(method.kwargs["value"], "Encoder Blend")
                self.assertEqual(strength.kwargs["value"], 1.0)
                self.assertEqual([field for field, _ in instance.infotext_fields], [live, automatic, method, strength])
                info = {INFO_KEY: "MOSS-Image / Token Scale v1", STRENGTH_KEY: "0.5", AUTOMATIC_KEY: "True"}
                self.assertEqual([read(info) for _, read in instance.infotext_fields], [True, True, "Token Scale", 0.5])
                self.assertEqual([read({}) for _, read in instance.infotext_fields], [None] * 4)
                self.assertFalse(instance.show(True))
                path = pathlib.Path(d) / "neo-prompt-weighting.json"
                self.assertIn("Active: ON / Next launch: OFF", live.event["fn"](False, True))
                self.assertFalse(path.exists())
                label, pending = module.toggle_startup(False, False)
                self.assertTrue(pending)
                self.assertTrue(StartupSetting(path).active)
                self.assertIn("Active: OFF / Next launch: ON / Restart required", label)
                self.assertFalse(module._SETTING.active)

                with patch.object(module, "condition", side_effect=lambda p, native, **kwargs: native()) as apply:
                    started, off, next_on = Base(), Base(), Base()
                    instance.process_batch(started, True)
                    self.assertIn("setup_conds", vars(started))
                    started_hook = started.setup_conds
                    instance.process_batch(off, False)
                    self.assertNotIn("setup_conds", vars(off))
                    self.assertEqual(off.setup_conds(), "native")
                    self.assertIs(started.setup_conds, started_hook)
                    # The one-shot wrapper restores normal descriptor lookup before conditioning.
                    self.assertEqual(started.setup_conds(), "native")
                    self.assertNotIn("setup_conds", vars(started))
                    instance.process_batch(next_on, True, True, "V-Scaling", 0.5)
                    self.assertEqual(next_on.setup_conds(), "native")
                    self.assertNotIn("setup_conds", vars(next_on))
                    self.assertEqual([call.args[0] for call in apply.call_args_list], [started, next_on])
                    self.assertEqual([call.kwargs["automatic"] for call in apply.call_args_list], [False, True])
                    self.assertEqual(apply.call_args.kwargs["method"], "V-Scaling")
                    self.assertEqual(apply.call_args.kwargs["strength"], 0.5)

                    other = type("OtherProcessing", (Base,), {})()
                    instance.process_batch(other, True)
                    self.assertNotIn("setup_conds", vars(other))

                    # Foreign wrappers can run before or after this extension.
                    for foreign_first in (True, False):
                        p = Base()
                        if not foreign_first:
                            instance.process_batch(p, True)
                        native = p.setup_conds
                        def wrapper(native=native):
                            return native() + " + foreign"
                        p.setup_conds = wrapper
                        if foreign_first:
                            instance.process_batch(p, True)
                        self.assertIs(p.setup_conds, wrapper)
                        self.assertEqual(p.setup_conds(), "native + foreign")
                        self.assertIn("Standby", p.extra_generation_params[STATUS_KEY])
                        instance.postprocess(p, None)
                        self.assertIs(p.setup_conds, wrapper)

                # Forge supplies a slice of Script arguments for each reservation.
                symbols = {
                    "OPT_HIDE": "negpip_hide", "OPT_ACT": "negpip_active",
                    "minusgetter": r"\([^)]*:\s*-\d+(?:\.\d+)?\)",
                }
                def foreign_batch(self, p, *args):
                    pass
                symbols["process_batch"] = types.FunctionType(foreign_batch.__code__, symbols)
                legacy = type("LegacyNegPiP", (), {"process_batch": symbols["process_batch"]})()
                legacy.args_from, legacy.args_to = 1, 2
                legacy.filename = "extensions/renamed/scripts/other.py"
                legacy.active = True
                weight_symbols = {"any_weighted": object()}
                weight_symbols["process_batch"] = types.FunctionType(foreign_batch.__code__, weight_symbols)
                weighted = type("WeightedNegPiP", (), {"process_batch": weight_symbols["process_batch"]})()
                weighted.is_moss = True
                weighted.active = False
                unrelated = types.SimpleNamespace(filename="extensions/negpip/scripts/negpip.py", active=True)
                p = Base()
                p.prompts = ["(cat:1.2)"]
                p.negative_prompts = [""]
                p.script_args = [True, True, False, 1.0]
                p.scripts = types.SimpleNamespace(alwayson_scripts=[legacy, weighted, unrelated])
                decisions = []
                for active in (False, True, False):
                    instance.before_process_batch(p, True)
                    weighted.active = active
                    decisions.append(module.conflict_reason(p))
                self.assertEqual(decisions, [None, "Standby — NegPiP active", None])
                p.prompts = ["(cat:1.2), (dog:-1)"]
                p.script_args[1] = False
                instance.before_process_batch(p, True)
                self.assertIsNone(module.conflict_reason(p))
                shared.opts.negpip_hide = True
                shared.opts.negpip_active = True
                instance.before_process_batch(p, True)
                p.prompts = ["(cat:1.2), "]
                self.assertIn("negative weighting", module.conflict_reason(p))
                p.extra_generation_params["NegPiP"] = True
                instance.before_process_batch(p, True)
                self.assertIsNone(module.conflict_reason(p))

                _, pending = module.toggle_startup(pending, True)
                self.assertFalse(pending)
                self.assertFalse(StartupSetting(path).active)


@unittest.skipIf(torch is None, "PyTorch is needed for CPU conditioning fixtures")
class Conditioning(unittest.TestCase):
    def test_strength_and_moss_token_scale(self):
        p, _, native, kwargs = self.fixture("moss")
        result = condition(p, native, strength=0.5, **kwargs)
        self.assertAlmostEqual(result.flatten()[2].item(), 32 + (ord("c") - 32) * 1.1, places=4)
        self.assertEqual(p.extra_generation_params[STRENGTH_KEY], 0.5)
        result = condition(p, native, method="Token Scale", **kwargs)
        self.assertAlmostEqual(result.flatten()[2].item(), ord("c") * 1.2, places=4)
        self.assertIn("Token Scale", p.extra_generation_params[INFO_KEY])
        neutral = condition(p, native, method="V-Scaling", strength=0, **kwargs)
        p.prompts = ["cat"]
        self.assertTrue(torch.equal(neutral, native()))
        p, _, native, kwargs = self.fixture("krea")
        scaled = condition(p, native, method="Token Scale", **kwargs)
        self.assertTrue(torch.allclose(scaled[0, :, 2, 0], torch.full((12,), ord("c") * 1.2)))
        self.assertIn("Krea 2 / Token Scale", p.extra_generation_params[INFO_KEY])
        self.assertTrue(torch.equal(condition(p, native, method="V-Scaling", **kwargs), native()))
        self.assertIn("requires MOSS", p.extra_generation_params[STATUS_KEY])

    def test_moss_v_scaling_changes_only_value_and_text_and_releases_hooks(self):
        class Projection(torch.nn.Module):
            def forward(self, tensor):
                return tensor.clone()

        joint = torch.arange(48, dtype=torch.float32).view(2, 4, 6)
        for fused in (False, True):
            with self.subTest(fused=fused):
                projection = Projection()
                cases = MossValues.__new__(MossValues)
                cases.text_dim = 2
                cases.projections = [(projection, fused)]
                cases.applied, cases.failure = False, None
                call = cases.wrapper({(0, 2): [(0.5, 2)], (1, 2): [None]})
                cross = torch.ones(2, 2, 2)

                def sample(x, t, c_crossattn, cross=cross, projection=projection):
                    self.assertIs(c_crossattn, cross)
                    return projection(joint)

                args = {"input": torch.zeros(2, 1, 1, 2), "timestep": 0,
                        "cond_or_uncond": [0, 1], "c": {"c_crossattn": cross}}
                expected = joint.clone()
                start = 4 if fused else 0
                expected[0, -2, start:] *= 0.5
                expected[0, -1, start:] *= 2
                self.assertTrue(torch.equal(call(sample, args), expected))
                self.assertTrue(cases.applied)
                self.assertIsNone(cases.failure)
                self.assertFalse(projection._forward_hooks)

                def interrupted(*args, **kwargs):
                    raise RuntimeError("interrupted")

                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    call(interrupted, args)
                self.assertFalse(projection._forward_hooks)

    def test_v_scaling_job_preserves_public_width_and_reports_only_after_sample(self):
        from test_moss_values import Patcher

        p, engine, native, kwargs = self.fixture("moss")
        layer = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1)
        model = type("MOSSImage", (), {"__module__": "backend.nn.moss_image"})()
        model.text_embedder = types.SimpleNamespace(proj=types.SimpleNamespace(in_features=1))
        model.layers = [types.SimpleNamespace(fused_qkv=False, proj={"v": layer})]
        unet = Patcher(types.SimpleNamespace(diffusion_model=model))
        p.sd_model.forge_objects = types.SimpleNamespace(unet=unet)
        p.cfg_scale = 3
        p.negative_prompts = ["(dog:0.5)"]
        case = self

        class Job:
            def sample(self):
                values, cleanup = self._neo_pw_values
                values.install(self, cleanup)
                clone = self.sd_model.forge_objects.unet
                before = clone.model_options["sampler_pre_cfg_function"][0]
                c, uc = self.c.batch[0][0].schedules[0].cond, self.uc[0][0].cond
                case.assertEqual(c.shape, (7, 1))
                case.assertEqual(uc.shape, (7, 1))
                case.assertNotIn(INFO_KEY, self.extra_generation_params)
                def group(row):
                    return [{"model_conds": {"c_crossattn": types.SimpleNamespace(cond=row.unsqueeze(0))}}]
                x = torch.ones(1, 1, 1, 2)
                opts = before(clone.model, group(c), group(uc), x, 1, {})[-1]
                fn = opts["model_function_wrapper"]
                def predict(x, t, c_crossattn):
                    return layer(torch.ones(2, 2 + c_crossattn.shape[1], 1))
                return fn(predict, {"input": x.expand(2, -1, -1, -1), "timestep": 1, "cond_or_uncond": [1, 0],
                                    "c": {"c_crossattn": torch.stack([uc, c])}})

        job = Job()
        vars(job).update(vars(p))
        def setup():
            neg = engine._tokenize_with_weights(job.negative_prompts[0], [])
            uc = engine.text_encoder.encode_token_weights(neg)[0][0]
            job.uc = [[types.SimpleNamespace(cond=uc)]]
            term = types.SimpleNamespace(schedules=[types.SimpleNamespace(cond=native()[0])])
            job.c = types.SimpleNamespace(batch=[[term]])

        with torch.inference_mode():
            condition(job, setup, method="V-Scaling", **kwargs)
            self.assertNotIn(INFO_KEY, job.extra_generation_params)
            output = job.sample()
        self.assertTrue(torch.equal(output[0, 4:7], torch.full((3, 1), .5)))
        self.assertTrue(torch.equal(output[1, 4:7], torch.full((3, 1), 1.2)))
        self.assertIn("V-Scaling", job.extra_generation_params[INFO_KEY])
        self.assertIs(job.sd_model.forge_objects.unet, unet)
        self.assertNotIn("sample", vars(job))
        self.assertFalse(layer._forward_hooks)

    def test_native_inference_mode_wrapper_and_external_wrappers(self):
        source = "moss_image.py"
        def native(self, prompt):
            return torch.is_inference_mode_enabled()

        native.__code__ = native.__code__.replace(co_filename=source)
        module = "backend.diffusion_engine.moss_image"
        model = type("MOSSImage", (), {"__module__": module,
                                       "get_learned_conditioning": torch.inference_mode()(native)})()
        method = type(model).get_learned_conditioning
        native_module = types.SimpleNamespace(__file__=source)
        with patch.dict(sys.modules, {module: native_module}):
            self.assertTrue(owns_native_method(model, "get_learned_conditioning"))
            self.assertTrue(model.get_learned_conditioning("cat"))

            @wraps(method)
            def outsider(self, prompt):
                return method(self, prompt)

            for override in (outsider, torch.inference_mode()(outsider)):
                with patch.object(type(model), "get_learned_conditioning", override):
                    self.assertFalse(owns_native_method(model, "get_learned_conditioning"))
            model.get_learned_conditioning = method.__get__(model)
            self.assertFalse(owns_native_method(model, "get_learned_conditioning"))

    def test_native_inference_mode_wrapper_with_copied_code(self):
        # PyTorch 2.15 rebuilds each wrapper's code to label its stack frame.
        # Exercise that behavior on earlier versions of PyTorch as well.
        for module, class_name in (("backend.diffusion_engine.moss_image", "MOSSImage"),
                                   ("backend.diffusion_engine.krea", "Krea2")):
            with self.subTest(model=class_name):
                source = module.rsplit(".", 1)[-1] + ".py"
                def native(self, prompt):
                    return torch.is_inference_mode_enabled()

                native.__code__ = native.__code__.replace(co_filename=source)
                decorated = torch.inference_mode()(native)
                probe = torch.inference_mode()(lambda: None)
                decorated.__code__ = decorated.__code__.replace()
                self.assertIsNot(decorated.__code__, probe.__code__)
                self.assertEqual(decorated.__code__, probe.__code__)

                model = type(class_name, (), {"__module__": module, "get_learned_conditioning": decorated})()
                with patch.dict(sys.modules, {module: types.SimpleNamespace(__file__=source)}):
                    self.assertTrue(owns_native_method(model, "get_learned_conditioning"))
                    self.assertTrue(model.get_learned_conditioning("cat"))

    def fixture(self, family):
        layers = family == "krea"
        class TextEncoder:
            def __init__(self):
                self.special_tokens = {"pad": 32}
            def forward(self, args):
                rows = torch.tensor(args, dtype=torch.float32).unsqueeze(-1)
                return (rows.unsqueeze(1).repeat(1, 12, 1, 1) if layers else rows, None)
            def encode_token_weights(self, x):
                ids = [t for t, _ in x[0]]
                return self.forward([ids])
        TextEncoder.__module__ = "backend.text_processing._comfy"
        TextEncoder.__name__ = "SDClipModel"

        class Engine:
            llama_template = "AB{}CD"
            tokenizer = types.SimpleNamespace(tokenizer=CharTokenizer())
            def __init__(self):
                self.text_encoder = TextEncoder()
            def _tokenize_with_weights(self, text, images):
                if layers:
                    text = text.strip()
                return [[(ord(c), 1.) for c in self.llama_template.format(text)]]
        Engine.__module__ = "backend.text_processing.krea2_engine" if layers else "backend.text_processing.moss_image_engine"
        Engine.__name__ = "Qwen3VL4BEngine" if layers else "Qwen359BEngine"

        class Model:
            text_processing_engine_qwen = Engine()
            def get_learned_conditioning(self):
                pass
        Model.__module__ = "backend.diffusion_engine.krea" if layers else "backend.diffusion_engine.moss_image"
        Model.__name__ = "Krea2" if layers else "MOSSImage"

        p = types.SimpleNamespace(sd_model=Model(), cfg_scale=1, prompts=["(cat:1.2)"],
                                  negative_prompts=["(dog:-1)"], cached_c=["old"],
                                  cached_uc=["old"], extra_generation_params={})
        engine = p.sd_model.text_processing_engine_qwen
        def native():
            pairs = engine._tokenize_with_weights(p.prompts[0], [])
            return engine.text_encoder.encode_token_weights(pairs)[0]
        settings = types.SimpleNamespace(moss_do_reference="Disable", krea2_do_reference=False)
        kwargs = {"opts": settings, "dynamic_args": types.SimpleNamespace(), "conflict": lambda: None,
                  "intermediate_device": lambda: "cpu", "empty_tokens": lambda s, n: [s["pad"]] * n}
        return p, engine, native, kwargs

    def test_two_tensor_shapes_and_real_weight_application(self):
        for name in ("krea", "moss"):
            with self.subTest(name=name):
                p, engine, native, kwargs = self.fixture(name)
                cache = p.cached_c
                result = condition(p, native, **kwargs)
                self.assertAlmostEqual(result.flatten()[2].item(), 32 + (ord("c") - 32) * 1.2, places=4)
                self.assertEqual(result[..., 0, :].flatten()[0].item(), ord("A"))
                self.assertEqual(result.shape[-2], 7)
                self.assertIn("Encoder blend", p.extra_generation_params[INFO_KEY])
                self.assertIs(p.cached_c, cache)
                self.assertNotIn("_tokenize_with_weights", vars(engine))
                self.assertNotIn("encode_token_weights", vars(engine.text_encoder))
                p.prompts = ["cat"]
                self.assertTrue(torch.equal(native(), condition(p, native, **kwargs)))
                self.assertNotIn(INFO_KEY, p.extra_generation_params)

    def test_neutral_is_clean_prompt_and_reference_conflict_noop(self):
        p, _, native, kwargs = self.fixture("moss")
        p.prompts = ["(cat:1.0)"]
        neutral = condition(p, native, **kwargs)
        p.prompts = ["cat"]
        self.assertTrue(torch.equal(neutral, native()))
        p.prompts = ["(cat:.8)"]
        self.assertLess(condition(p, native, **kwargs).flatten()[2].item(), ord("c"))
        for k in ("conflict", "reference", "json", "hires"):
            p, _, native, kwargs = self.fixture("moss")
            if k == "conflict":
                kwargs["conflict"] = lambda: "Standby — NegPiP active"
            elif k == "reference":
                kwargs["opts"].moss_do_reference = "Moss-Image-Edit"
            elif k == "json":
                p.prompts = ['{"caption":"(cat:1.2)"}']
            else:
                p.enable_hr = True
            self.assertTrue(torch.equal(native(), condition(p, native, **kwargs)))
            self.assertNotIn(INFO_KEY, p.extra_generation_params)

    def test_later_owner_is_preserved_during_unwind(self):
        from neo_prompt_weighting.adapter import override
        obj = types.SimpleNamespace()
        with override(obj, "method", object()):
            obj.method = "foreign"
        self.assertEqual(obj.method, "foreign")
        with override(obj, "method", object()):
            del obj.method
        self.assertNotIn("method", vars(obj))

    def test_restore_even_if_conditioning_throws(self):
        p, engine, _, kwargs = self.fixture("krea")
        cache = p.cached_c
        def boom():
            self.assertIsNot(p.cached_c, cache)
            raise RuntimeError("mock failure")
        with self.assertRaises(RuntimeError):
            condition(p, boom, **kwargs)
        self.assertIs(p.cached_c, cache)
        self.assertNotIn("_tokenize_with_weights", vars(engine))
        self.assertNotIn("encode_token_weights", vars(engine.text_encoder))

    def test_bad_dimensions(self):
        with self.assertRaises(Unsupported):
            rescale_embeddings(torch.zeros((2, 4, 3, 2)), [1., .8])

    def test_neutral_and_bad_weights_follow_native_input(self):
        for name in ("krea", "moss"):
            p, _, native, kwargs = self.fixture(name)
            for text in ("(cat:-1)", "(cat:1.2", '{"a":"(cat:1.2)"}',
                         "[cat:dog:0.5] (cat:1.2)", "(cat:1.2) AND dog"):
                with self.subTest(family=name, text=text):
                    p.prompts = [text]
                    self.assertTrue(torch.equal(condition(p, native, **kwargs), native()))
                    self.assertNotIn(INFO_KEY, p.extra_generation_params)

    def test_automatic_and_extended_weights_keep_native_fallback(self):
        for family in ("moss", "krea"):
            p, _, native, kwargs = self.fixture(family)
            p.prompts = ["((cat))"]
            self.assertTrue(torch.equal(condition(p, native, **kwargs), native()))
            result = condition(p, native, automatic=True, **kwargs)
            self.assertAlmostEqual(result.flatten()[2].item(), 32 + (ord("c") - 32) * 1.21, places=4)
            self.assertTrue(p.extra_generation_params[AUTOMATIC_KEY])
            p.prompts = ["(cat:0)"]
            self.assertEqual(condition(p, native, **kwargs).flatten()[2].item(), 32)
            self.assertNotIn(AUTOMATIC_KEY, p.extra_generation_params)
            p.prompts = ["(cat:2.5)"]
            result = condition(p, native, **kwargs)
            self.assertEqual(result.flatten()[2].item(), 32 + (ord("c") - 32) * 2.5)
            p.prompts = ["(cat:" + "9" * 39 + ")"]
            self.assertTrue(torch.equal(condition(p, native, **kwargs), native()))
            self.assertIn("precision", p.extra_generation_params[STATUS_KEY])
            self.assertNotIn(INFO_KEY, p.extra_generation_params)

    def test_one_invalid_offset_skips_the_entire_batch(self):
        for name in ("krea", "moss"):
            p, engine, native, kwargs = self.fixture(name)
            p.cfg_scale = 2
            p.negative_prompts = ["(dog:.8)"]

            class BadOffsets(CharTokenizer):
                def __call__(self, text, return_offsets_mapping=False):
                    mapped = super().__call__(text, return_offsets_mapping)
                    if "dog" in text:
                        mapped["input_ids"][0] += 1
                    return mapped

            engine.tokenizer = types.SimpleNamespace(tokenizer=BadOffsets())
            calls = []

            def both(calls=calls, p=p, engine=engine, native=native):
                calls.append(p.cached_c)
                negative = engine._tokenize_with_weights(p.negative_prompts[0], [])
                return native(), engine.text_encoder.encode_token_weights(negative)[0]

            positive, negative = condition(p, both, **kwargs)
            self.assertEqual(len(calls), 1)
            self.assertIs(calls[0], p.cached_c)
            self.assertEqual(positive.shape[-2], len("AB(cat:1.2)CD"))
            self.assertEqual(negative.shape[-2], len("AB(dog:.8)CD"))
            self.assertIn("token IDs", p.extra_generation_params[STATUS_KEY])
            self.assertNotIn(INFO_KEY, p.extra_generation_params)

    def test_midway_failure_rolls_back_both_conditions_and_infotext(self):
        for family in ("moss", "krea"):
            for failure in ("shape", "missing", "nonfinite", "unhandled"):
                with self.subTest(family=family, failure=failure):
                    self._check_rollback(family, failure)

    def _check_rollback(self, family, failure):
        p, engine, native, kwargs = self.fixture(family)
        p.cfg_scale = 2
        p.negative_prompts = ["(dog:.8)"]
        p.c = "previous"
        p.sd_model.extra_generation_params = {"model": "native"}
        kwargs["dynamic_args"].last_extra_generation_params = {"before": 1}
        original_cache = p.cached_c
        original_forward = type(engine.text_encoder).forward
        calls = []

        def forward(encoder, rows):
            if len(rows) == 2 and ord("c") in rows[0]:
                if failure == "unhandled":
                    raise RuntimeError("host error")
                if failure == "missing":
                    return ()
                if failure == "shape":
                    return original_forward(encoder, rows[:1])
                out, _ = original_forward(encoder, rows)
                return out.fill_(float("inf")), None
            return original_forward(encoder, rows)

        def both():
            calls.append(p.cached_c)
            if len(calls) == 2:
                self.assertEqual(p.c, "previous")
                self.assertNotIn("uc", vars(p))
                self.assertEqual(p.sd_model.extra_generation_params, {"model": "native"})
                self.assertEqual(kwargs["dynamic_args"].last_extra_generation_params, {"before": 1})
            negative = engine._tokenize_with_weights(p.negative_prompts[0], [])
            p.uc = engine.text_encoder.encode_token_weights(negative)[0]
            if len(calls) == 1:
                p.sd_model.extra_generation_params["trial"] = "discard"
                kwargs["dynamic_args"].last_extra_generation_params.clear()
            p.c = native()
            return p.c

        with patch.object(type(engine.text_encoder), "forward", forward):
            if failure == "unhandled":
                with self.assertRaisesRegex(RuntimeError, "host error"):
                    condition(p, both, **kwargs)
                self.assertEqual(len(calls), 1)
                self.assertEqual(p.c, "previous")
            else:
                result = condition(p, both, **kwargs)
                self.assertEqual(result.shape[-2], len("AB(cat:1.2)CD"))
                self.assertEqual(p.uc.shape[-2], len("AB(dog:.8)CD"))
                self.assertEqual(len(calls), 2)
                self.assertIs(calls[1], original_cache)
                self.assertIn("Native fallback", p.extra_generation_params[STATUS_KEY])
        self.assertNotIn(INFO_KEY, p.extra_generation_params)
        self.assertIs(p.cached_c, original_cache)
        self.assertNotIn("_tokenize_with_weights", vars(engine))
        self.assertNotIn("encode_token_weights", vars(engine.text_encoder))
