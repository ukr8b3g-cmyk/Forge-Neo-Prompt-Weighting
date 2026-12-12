"""CPU checks for the MOSS sampler boundary and Forge's real CFG grouping."""
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from neo_prompt_weighting.moss_values import MossValues
from neo_prompt_weighting.weights import Unsupported

try:
    import torch
except ImportError:
    torch = None


class Patcher:
    def __init__(self, model):
        self.model = model
        self.model_options = {}

    def clone(self):
        clone = Patcher(self.model)
        clone.model_options = {k: list(v) if isinstance(v, list) else v for k, v in self.model_options.items()}
        return clone

    def add_sampler_pre_cfg_function(self, fn):
        self.model_options.setdefault("sampler_pre_cfg_function", []).append(fn)


@unittest.skipIf(torch is None, "requires PyTorch")
class ValueSampling(unittest.TestCase):
    def setUp(self):
        class Projection(torch.nn.Module):
            def forward(self, x):
                return x.clone()

        self.layers = [Projection(), Projection()]
        model = type("MOSSImage", (), {"__module__": "backend.nn.moss_image"})()
        model.text_embedder = NS(proj=NS(in_features=2))
        model.layers = [NS(fused_qkv=False, proj={"v": layer}) for layer in self.layers]
        self.unet = Patcher(NS(diffusion_model=model))
        self.values = MossValues(self.unet)
        self.c = torch.tensor([[[2., 3.], [4., 5.]]])
        self.uc = self.c + 20
        self.x = torch.ones(1, 1, 1, 2)
        self.reports = []

    def job(self, positive=(1.0, 2.5), negative=None):
        for text, weights in ((self.c, positive), (self.uc, negative)):
            encoded = (text, None)
            self.assertIs(self.values.remember(encoded, weights), encoded)
            self.assertEqual(text.shape[-1], 2)
        p = NS(c=NS(batch=[[NS(schedules=[NS(cond=self.c[0])])]]), uc=[[NS(cond=self.uc[0])]],
               sd_model=NS(forge_objects=NS(unet=self.unet)))
        self.values.bind(p)
        return p

    @staticmethod
    def group(text, **kw):
        return [{"model_conds": {"c_crossattn": NS(cond=text)}, **kw}]

    def wrapper(self, options=None):
        return self.values.pre_cfg(self.unet.model, self.group(self.c), self.group(self.uc),
                                   self.x, 1, options or {})[-1]["model_function_wrapper"]

    def run_job(self, fn):
        class Job:
            def sample(inner):
                values, cleanup = inner._neo_pw_values
                values.install(inner, cleanup)
                return fn(inner)

        p = Job()
        vars(p).update(vars(self.job()))
        self.values.prepare_sampling(p, lambda: self.reports.append("applied"), self.reports.append)
        try:
            return p.sample()
        finally:
            self.assertFalse(any(name in vars(p) for name in ("sample", "_neo_pw_sample", "_neo_pw_values")))
            self.assertFalse(any(layer._forward_hooks for layer in self.layers))

    def test_combined_cfg_reversed_and_separate_slg(self):
        self.job(negative=(0.0, 1.0))
        call = self.wrapper()
        for roles in ([1, 0], [0], [1]):
            rows = torch.cat([(self.c, self.uc)[role] for role in roles])
            args = {"c": {"c_crossattn": rows}, "cond_or_uncond": roles,
                    "input": self.x.expand(len(rows), -1, -1, -1), "timestep": 1}

            def model(x, t, c_crossattn, rows=rows):
                self.assertIs(c_crossattn, rows)
                return self.layers[0](torch.ones(len(rows), 4, 1))

            expected = torch.tensor([[1., 1., 1., 2.5] if r == 0 else [1., 1., 0., 1.] for r in roles])
            self.assertTrue(torch.equal(call(model, args).squeeze(-1), expected))
        self.assertIsNone(self.values.failure)

    def test_no_hook_no_success_and_normal_width_on_conflict(self):
        def sample(p):
            clone = p.sd_model.forge_objects.unet
            before = clone.model_options["sampler_pre_cfg_function"][0]
            options = before(clone.model, self.group(self.c), None, self.x, 1, {})[-1]
            fn = options["model_function_wrapper"]
            return fn(lambda x, t, c_crossattn: c_crossattn, {
                "c": {"c_crossattn": self.c}, "cond_or_uncond": [0], "input": self.x, "timestep": 1})
        self.assertIs(self.run_job(sample), self.c)
        self.assertIn("no active Value", self.reports[0])

    def test_foreign_wrapper_and_control_are_preserved(self):
        self.job()
        foreign = object()
        self.assertIs(self.wrapper({"model_function_wrapper": foreign}), foreign)
        self.assertIn("Standby", self.values.failure)
        self.values.failure = None
        original = self.group(self.c, control=object())
        result = self.values.pre_cfg(self.unet.model, original, None, self.x, 1, {})
        self.assertNotIn("model_function_wrapper", result[-1])
        self.assertIs(result[1], original)
        self.assertIn("ControlNet", self.values.failure)

    def test_changed_row_is_detected_even_with_same_length(self):
        self.job()
        result = self.values.pre_cfg(self.unet.model, self.group(self.uc), None, self.x, 1, {})
        self.assertNotIn("model_function_wrapper", result[-1])
        self.assertIn("changed", self.values.failure)

    def test_interruption_leaves_no_hook_or_callback_on_later_clone(self):
        def sample(p):
            current = p.sd_model.forge_objects
            current.unet = current.unet.clone()
            current.unet.add_sampler_pre_cfg_function("foreign")
            self.later = current.unet

            def fail(x, t, **kwargs):
                self.layers[0](torch.ones(1, 4, 1))
                raise RuntimeError("interrupted")
            return self.wrapper()(fail, {"c": {"c_crossattn": self.c}, "cond_or_uncond": [0],
                                        "input": self.x, "timestep": 1})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_job(sample)
        self.assertEqual(self.later.model_options["sampler_pre_cfg_function"], ["foreign"])
        self.assertEqual(self.reports, [])

    def test_overflow_or_wrong_layout_retries_current_pass_once(self):
        self.job()
        for shape, value in (((1, 4, 1), 60000.), ((1, 5, 1), 2.0)):
            self.values.failure = None
            calls = []

            def predict(x, t, calls=calls, shape=shape, value=value, **kwargs):
                calls.append(1)
                return self.layers[0](torch.full(shape, value, dtype=torch.float16))

            output = self.wrapper()(predict, {"c": {"c_crossattn": self.c}, "cond_or_uncond": [0],
                                              "input": self.x, "timestep": 1})
            self.assertEqual(len(calls), 2)
            self.assertTrue((output == value).all())
            self.assertTrue(self.values.failure)
            self.assertFalse(self.values.applied)
            self.assertFalse(self.layers[0]._forward_hooks)

    def test_partial_use_is_not_reported_as_a_clean_bypass(self):
        def sample(p):
            self.values.applied = True
            self.values.failure = "Standby — sampler replaced"
            return 17

        self.assertEqual(self.run_job(sample), 17)
        self.assertEqual(len(self.reports), 1)
        self.assertIn("Partial V-Scaling", self.reports[0])

    def test_unsupported_layout_or_dtype(self):
        with self.assertRaises(Unsupported):
            self.values.remember((self.c.to(torch.int32),), (1.0, 1.2))
        with self.assertRaises(Unsupported):
            self.values.remember((self.c,), (0.0, float("nan")))
        self.unet.model.diffusion_model.layers[0].proj.clear()
        with self.assertRaisesRegex(Unsupported, "layout"):
            MossValues(self.unet)

    @unittest.skipUnless(os.environ.get("FORGE_NEO_SOURCE"), "optional Forge Neo source tree")
    def test_actual_moss_block_qk_and_image_values_unchanged(self):
        # Replace only the GPU helpers. Run Forge's projection selection, QKV
        # split, attention arguments and residual path with tiny CPU tensors.
        from contextlib import nullcontext
        root = Path(os.environ["FORGE_NEO_SOURCE"])
        backend = types.ModuleType("backend")
        backend.__path__ = [str(root / "backend")]
        imports = {
            "backend": backend, "backend.args": NS(dynamic_args=None),
            "backend.attention": NS(attention_function=None),
            "backend.nn.flux": NS(EmbedND=None, timestep_embedding=None),
            "backend.operations": NS(main_stream_worker=nullcontext, weights_manual_cast=None),
            "backend.operations_mixed_precision": NS(linear_input_act=lambda layer, y, act: layer(y.chunk(2, -1)[0])),
            "backend.quant_ops": NS(ck=None), "backend.utils": NS(fp16_fix=lambda x: x, resize_to_batch_size=None),
        }
        with patch.dict(sys.modules, imports), torch.inference_mode():
            module = importlib.import_module("backend.nn.moss_image")
            saved = []

            def attention(q, k, v, *args):
                saved.append((q.clone(), k.clone(), v.clone()))
                return v

            module.modulate = lambda x, *args: x
            module.attention = attention
            for fused in (True, False):
                with self.subTest(fused=fused):
                    layer = module.Block(4, 8, 1, fused_qkv=fused)
                    model = self.unet.model.diffusion_model
                    model.layers = [layer]
                    self.values = MossValues(self.unet)
                    self.job()
                    saved.clear()
                    tokens = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)

                    def model_fn(x, t, c_crossattn, layer=layer, tokens=tokens):
                        return layer(tokens.clone(), [torch.ones(1)] * 6, None)

                    model_fn(None, None, self.c)
                    self.wrapper()(model_fn, {"input": self.x, "timestep": 1, "cond_or_uncond": [0],
                                              "c": {"c_crossattn": self.c}})
                    q, k, v = saved[0]
                    q2, k2, v2 = saved[1]
                    self.assertTrue(torch.equal(q, q2) and torch.equal(k, k2))
                    self.assertTrue(torch.equal(v[:, :3], v2[:, :3]))
                    self.assertTrue(torch.equal(v[:, 3] * 2.5, v2[:, 3]))
                    self.assertTrue(self.values.applied)
                    self.assertFalse(any(m._forward_hooks for m in layer.proj.values()))

    @unittest.skipUnless(os.environ.get("FORGE_NEO_SOURCE"), "optional Forge Neo source tree")
    def test_forge_compiler_and_sampler_group_nonadjacent_images(self):
        root = Path(os.environ["FORGE_NEO_SOURCE"])
        backend = types.ModuleType("backend")
        backend.__path__ = [str(root / "backend")]
        backend.memory_management = NS(signal_empty_cache=False, get_free_memory=lambda device: 10000)
        backend.utils = NS()
        imports = {"backend": backend,
                   "backend.args": NS(args=NS(disable_gpu_warning=True),
                                      dynamic_args=NS(ref_latents=[], context_handler=None)),
                   "modules.shared": NS(batch_cond_uncond=True)}
        with patch.dict(sys.modules, imports), patch.object(sys, "path", [str(root), *sys.path]):
            parser = importlib.import_module("modules.prompt_parser")
            sampling = importlib.import_module("backend.sampling.sampling_function")
            compiler = importlib.import_module("backend.sampling.condition")
            texts = [self.c, torch.ones(1, 3, 2), self.c + 10]
            factors = [(1., 2.), (1., 1., 3.), (1., 4.)]
            for text, row in zip(texts, factors):
                self.values.remember((text, None), row)
            c = parser.MulticondLearnedConditioning((3,), [[parser.ComposableScheduledPromptConditioning(
                [parser.ScheduledPromptConditioning(8, value[0])])] for value in texts])
            self.values.bind(NS(c=c, uc=None))
            indices, tensors = parser.reconstruct_multicond_batch(c, 1)
            cond = compiler.compile_weighted_conditions(tensors, indices)
            self.assertEqual([r["batch_indices"] for r in cond], [[0, 2], [1]])
            model = self.unet.model
            model.memory_required = lambda shape: 1

            def predict(x, t, c_crossattn, **kwargs):
                self.assertEqual(c_crossattn.shape[2], 2)
                joint = torch.ones(len(x), 2 + c_crossattn.shape[1], 1)
                return self.layers[1](joint)[:, -1:].reshape(-1, 1, 1, 1).expand_as(x)

            model.apply_model = predict
            output = sampling.sampling_function_inner(model, self.x.expand(3, 1, 1, 2), torch.ones(3),
                                                       None, cond, 1.,
                                                       {"sampler_pre_cfg_function": [self.values.pre_cfg]})
            self.assertIsNone(self.values.failure)
            self.assertEqual(output[:, 0, 0, 0].tolist(), [2., 3., 4.])
