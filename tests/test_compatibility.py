"""Distribution checks for replay, numerical parity and the Krea 2 CPU path."""
import importlib
import math
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from neo_prompt_weighting.adapter import (
    AUTOMATIC_KEY,
    INFO_KEY,
    METHOD_KEY,
    STATUS_KEY,
    STRENGTH_KEY,
    condition,
    settings_from_infotext,
)
from neo_prompt_weighting.weights import (
    Unsupported,
    pack,
    parse,
    rescale_embeddings,
    scale_tokens,
)

try:
    import torch
except ImportError:
    torch = None


class Replay(unittest.TestCase):
    def test_recognized_and_unrelated_infotext(self):
        original = {INFO_KEY: "Krea 2 / Encoder blend v1"}
        self.assertEqual(settings_from_infotext(original), (True, False, "Encoder Blend", 1.0))
        explicit = {INFO_KEY: "MOSS-Image / explicit 1.0", METHOD_KEY: "V-Scaling",
                    STRENGTH_KEY: "0", AUTOMATIC_KEY: "True"}
        self.assertEqual(settings_from_infotext(explicit), (True, True, "V-Scaling", 0.0))
        for bad in ({}, {STATUS_KEY: "Standby"}, {INFO_KEY: "Unknown / Token Scale v1"},
                    {INFO_KEY: "Krea 2 / V-Scaling v1"}, {**original, STATUS_KEY: "Partial"},
                    {**original, METHOD_KEY: "Token Scale"}, {**original, AUTOMATIC_KEY: "no"},
                    {**original, STRENGTH_KEY: "NaN"}, {**original, STRENGTH_KEY: "2.5"}):
            self.assertEqual(settings_from_infotext(bad), (None,) * 4)

    def test_malformed_native_and_fast_tokens_fail_closed(self):
        plan = parse("(a:1.2)")
        class Tokenizer:
            is_fast = True

            def __call__(self, *args, **kwargs):
                return {"input_ids": [31], "offset_mapping": None}
        for packed in (None, [], [[None]], [[()]], [[(31, 1.0)]]):
            with self.assertRaises(Unsupported):
                pack("a", plan, lambda *args, packed=packed: packed, "{}", Tokenizer(), [])


@unittest.skipIf(torch is None, "requires PyTorch")
class TensorMath(unittest.TestCase):
    def test_sparse_and_dense_match_reference_on_both_layouts(self):
        for dims in ((2, 9, 3), (2, 12, 9, 3)):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                x = torch.linspace(-3, 7, math.prod(dims)).view(dims).to(dtype)
                snapshot = x.clone()
                for row in ((1., 1., 1., 0., .1, 1., 1., 1., 1.),
                            (0., 1., 1.1, .1, 1., 1., 1., 2., 2.5), (1.,) * 9):
                    coeff = torch.tensor(row).view(-1, 1)
                    a, b = x[:1].float(), x[1:].float()
                    ref = torch.where(coeff == 1, a, torch.where(coeff == 0, b, b + (a - b) * coeff))
                    self.assertTrue(torch.equal(rescale_embeddings(x, row), ref.to(dtype)))
                    self.assertTrue(torch.equal(scale_tokens(x[:1], row), (a * coeff).to(dtype)))
                    self.assertTrue(torch.equal(x, snapshot))

    def test_overflow_and_nonfinite_outside_target(self):
        for apply, rows in ((scale_tokens, 1), (rescale_embeddings, 2)):
            x = torch.ones(rows, 12, 5, 4)
            for bad in (float("inf"), float("nan"), -float("inf")):
                x[0, 1, 0, 0] = bad
                with self.assertRaisesRegex(Unsupported, "non-finite"):
                    apply(x, (1, 1, 2, 1, 1))
            x.fill_(1)
            x[0, 1, 2, 0] = 60000
            with self.assertRaisesRegex(Unsupported, "non-finite"):
                apply(x.half(), (1, 1, 2, 1, 1))

    @unittest.skipUnless(os.environ.get("FORGE_NEO_SOURCE"), "optional Forge Neo source tree")
    def test_krea_native_engine_tokenizer_and_12_layer_reshape(self):
        # The transformer weights are replaced with a deterministic CPU fixture.
        # The Forge tokenizer, SDClipModel, Krea template, mask, slicing and
        # final [tokens, 12, 2560] layout all execute from the installed host.
        from transformers import Qwen2Tokenizer
        root = Path(os.environ["FORGE_NEO_SOURCE"])
        backend = types.ModuleType("backend")
        backend.__path__ = [str(root / "backend")]
        backend.memory_management = NS(intermediate_device=lambda: "cpu")
        processing = types.ModuleType("backend.text_processing")
        processing.__path__ = [str(root / "backend/text_processing")]
        processing.emphasis = NS(uses_emphasis=lambda text: False)
        dynamic = NS(last_extra_generation_params={})
        imports = {"backend": backend, "backend.args": NS(dynamic_args=dynamic),
                   "backend.text_processing": processing}

        class Embedding(torch.nn.Module):
            weight = torch.empty(0)

            def forward(self, ids):
                return ids.remainder(19).float().unsqueeze(-1) + 1

        class Transformer(torch.nn.Module):
            num_layers = 36

            def get_input_embeddings(self):
                return Embedding()

            def forward(self, ids, mask, *, embeds, intermediate_output, **kwargs):
                offsets = torch.arange(len(intermediate_output)).view(1, -1, 1, 1).float()
                encoded = embeds.unsqueeze(1) * mask[:, None, :, None] + offsets + 1
                return None, encoded.expand(-1, -1, -1, 2560)

        with patch.dict(sys.modules, imports), torch.inference_mode():
            source = importlib.import_module("backend.text_processing.krea2_engine")
            comfy = importlib.import_module("backend.text_processing._comfy")
            tokenizer = Qwen2Tokenizer.from_pretrained(
                str(root / "backend/huggingface/krea/Krea-2-Raw/tokenizer"), local_files_only=True)
            engine = source.Qwen3VL4BEngine(Transformer(), tokenizer)
            model = type("Krea2", (), {"__module__": "backend.diffusion_engine.krea",
                                       "get_learned_conditioning": lambda self, texts: engine(texts)})()
            model.text_processing_engine_qwen = engine
            job = NS(sd_model=model, cfg_scale=3, extra_generation_params={},
                     prompts=["  a (red:1.5) ribbon"], negative_prompts=["(blur:0.5)"])
            def native():
                return engine(job.prompts)[0], engine(job.negative_prompts)[0]

            plain = engine(["a red ribbon", "blur"])
            for method in ("Token Scale", "Encoder Blend"):
                actual = condition(job, native, opts=NS(krea2_do_reference=False), dynamic_args=dynamic,
                                   conflict=lambda: None, intermediate_device=lambda: "cpu",
                                   empty_tokens=comfy.gen_empty_tokens, forge_root=str(root), method=method)
                self.assertIn("Krea 2", job.extra_generation_params[INFO_KEY])
                for output, base, index, weight in zip(actual, plain, (1, 0), (1.5, .5)):
                    self.assertEqual(tuple(output.shape[1:]), (12, 2560))
                    expected = base.clone()
                    neutral = 0 if method == "Token Scale" else torch.arange(1., 13.).view(-1, 1)
                    expected[index] = neutral + (base[index] - neutral) * weight
                    self.assertTrue(torch.equal(output, expected))
                self.assertNotIn("_tokenize_with_weights", vars(engine))
                self.assertNotIn("encode_token_weights", vars(engine.text_encoder))
