"""Optional integration check against the installed Forge Neo source tree."""
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from neo_prompt_weighting.adapter import local_offset_tokenizer
from neo_prompt_weighting.weights import Unsupported, pack, parse


@unittest.skipUnless(os.environ.get("FORGE_NEO_SOURCE"), "optional Forge Neo source tree")
class PinnedTokenizers(unittest.TestCase):
    def test_real_qwen_ids_offsets_and_native_packing(self):
        from transformers import Qwen2Tokenizer

        root = Path(os.environ["FORGE_NEO_SOURCE"])
        # No Forge launcher, checkpoint or GPU. Stub only the imports not used
        # by the tokenizer, then run the native _tokenize_with_weights method.
        names = {
            "backend": types.SimpleNamespace(__path__=[str(root / "backend")], memory_management=None),
            "backend.args": types.SimpleNamespace(dynamic_args=None),
            "backend.text_processing": types.SimpleNamespace(
                __path__=[str(root / "backend/text_processing")], emphasis=None
            ),
        }
        for name, attrs in tuple(names.items()):
            module = types.ModuleType(name)
            module.__dict__.update(vars(attrs))
            module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=hasattr(attrs, "__path__"))
            names[name] = module
        with patch.dict(sys.modules, names), patch.object(sys, "path", [str(root), *sys.path]):
            extra_networks = importlib.import_module("modules.extra_networks")
            prompt_parser = importlib.import_module("modules.prompt_parser")
            comfy = importlib.import_module("backend.text_processing._comfy")
            def offset_text(text):
                return comfy.unescape_important(comfy.escape_important(text))

            for model, folder, module, klass, pad in (
                ("MOSS-Image", "OpenMOSS-Team/MOSS-Image-SFT", "moss_image_engine", "Qwen359BEngine", 248044),
                ("Krea 2", "krea/Krea-2-Raw", "krea2_engine", "Qwen3VL4BEngine", 151643),
            ):
                with self.subTest(model=model):
                    source = importlib.import_module("backend.text_processing." + module)
                    # Read the template literal from the actual constructor by stubbing the
                    # model wrapper, while retaining the actual SDTokenizer implementation.
                    original = Qwen2Tokenizer.from_pretrained(
                        str(root / "backend/huggingface" / folder / "tokenizer"), local_files_only=True
                    )
                    with patch.object(source, "SDClipModel", return_value=None):
                        engine = getattr(source, klass)(None, original)
                    self.assertIsInstance(engine.tokenizer, comfy.SDTokenizer)
                    self.assertEqual(engine.tokenizer.pad_token, pad)
                    offset = local_offset_tokenizer(str(root), model)
                    for text in ("digital art, (cute:1.2) blonde girl, blue ribbon",
                                 "a blonde cat maid, (blue ribbon:0.8)",
                                 "a cat wearing a (猫耳:1.2) headband",
                                 "a maid with a (blue ribbon:1.0)",
                                 "( 猫耳 :1.0)",
                                 r"naruto \(series\), (red eyes:1.2), a (青いリボン:0.8)",
                                 r"(hero \(series\):1.2) with (red eyes:0.8)",
                                 r"(hero \(series\):1.2) , (red eyes:0.8)",
                                 "<lora:example:0.8> (cat:1.2)",
                                 "(cat:1.2) <lora:example:0.8>",
                                 "  (猫耳:1.2)\n(blue ribbon:.8)  "):
                        with self.subTest(text=text):
                            prompts, _ = extra_networks.parse_prompts([text])
                            _, flat, _ = prompt_parser.get_multicond_prompt_list(prompt_parser.SdConditioning(prompts))
                            _, scheduled = prompt_parser.get_learned_conditioning_prompt_schedules(flat, 10)[0][0]
                            if model == "MOSS-Image":
                                scheduled = scheduled.strip()
                            clean, spans = parse(scheduled)
                            weighted, changed = pack(scheduled, (clean, spans), engine._tokenize_with_weights,
                                                     engine.llama_template, offset, [], strip_body=True,
                                                     offset_text=offset_text)
                            self.assertTrue(changed)
                            self.assertEqual([t for t, _ in weighted[0]],
                                             [t for t, _ in engine._tokenize_with_weights(clean.strip(), [])[0]])
                            if spans[0][2] != 1:
                                self.assertIn(spans[0][2], [w for _, w in weighted[0]])
                            if text.startswith("(hero"):
                                self.assertEqual(offset.decode([t for t, w in weighted[0] if w == 1.2]).strip(),
                                                 "hero (series)")
                                self.assertEqual(offset.decode([t for t, w in weighted[0] if w == .8]).strip(),
                                                 "red eyes")
                            elif "\\(series\\)" in text:
                                tokens = weighted[0]
                                red = [token for token, weight in tokens if weight == 1.2]
                                ribbon = [token for token, weight in tokens if weight == 0.8]
                                self.assertEqual(offset.decode(red).strip(), "red eyes")
                                self.assertEqual(offset.decode(ribbon).strip(), "青いリボン")
                    # Qwen merges the closing literal parenthesis and comma into
                    # a single token. Never weight the comma outside the phrase.
                    joined = r"(hero \(series\):1.2), (red eyes:0.8)"
                    with self.assertRaisesRegex(Unsupported, "boundary"):
                        pack(joined, parse(joined), engine._tokenize_with_weights, engine.llama_template,
                             offset, [], strip_body=True, offset_text=offset_text)
                    for text, expected in (
                        ("((cute:1.2)), [blur]", {"cute": 1.32, "blur": 1 / 1.1}),
                        (r"naruto \(series\), (red eyes:2.5), [mist]", {"red eyes": 2.5, "mist": 1 / 1.1}),
                        ("a (青いリボン:0), [きらめき]", {"青いリボン": 0.0, "きらめき": 1 / 1.1}),
                    ):
                        with self.subTest(automatic=text):
                            _, flat, _ = prompt_parser.get_multicond_prompt_list(prompt_parser.SdConditioning([text]))
                            schedule = prompt_parser.get_learned_conditioning_prompt_schedules(flat, 10)[0]
                            self.assertEqual(len(schedule), 1)
                            _, body = schedule[0]
                            plan = parse(body, automatic=True)
                            pairs, changed = pack(body, plan, engine._tokenize_with_weights, engine.llama_template,
                                                  offset, [], strip_body=True, offset_text=offset_text)
                            self.assertTrue(changed)
                            for phrase, weight in expected.items():
                                ids = [token for token, value in pairs[0] if abs(value - weight) < 1e-10]
                                self.assertEqual(offset.decode(ids).strip(), phrase)
