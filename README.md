# ![Prompt Weighting for Forge Neo](docs/images/title.svg)

[日本語](README_ja.md) · **v0.9.1** · Forge Neo **txt2img**

Give a phrase more or less weight in MOSS-Image or Krea 2. Start with `a portrait with a (blue ribbon:1.2)`. Use `(blue ribbon:0.8)` to soften the same phrase. You can check the multipliers before generating.

![Original compact panel with the generation checkbox and the next-launch button](docs/images/original-panel.png)

*The original compact panel shows the two switches. See [First generation](#first-generation) for the current controls.*

v0.9.1 fixes standard Forge Neo conditioning detection on PyTorch 2.15. It also adds a Japanese/English switch and help that opens when you hover over a control.

## Installation

Use a Forge Neo installation with the built-in MOSS-Image or Krea 2 engine and its required model files. The extension uses Forge's local tokenizers and Python environment. It downloads no models and needs no extra packages.

**From a ZIP** — Download the extension ZIP from [Releases](https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting/releases/tag/v0.9.1). Close Forge Neo, unpack `Forge-Neo-Prompt-Weighting-v0.9.1.zip` and copy the enclosed `forge-neo-prompt-weighting` folder into `extensions`. Start Forge Neo. Check that `extensions/forge-neo-prompt-weighting/scripts/neo_prompt_weighting_extension.py` exists. Keep only one copy of the extension.

**From GitHub** — Open **Extensions → Install from URL**, paste the [repository](https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting) URL below and select **Install**. Restart Forge Neo.

```text
https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting.git
```

For a manual Git install, run this in Forge Neo's `extensions` directory.

```sh
git clone https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting.git forge-neo-prompt-weighting
```

To update a clean Git installation, run `git pull --ff-only` inside the extension folder. For a ZIP update, back up the old folder outside `extensions` and replace it with the new one. Restart Forge Neo after updating. The saved startup preference lives in the Forge data directory.

## First generation

1. In **txt2img**, choose the model and turn off reference mode, Hires.fix and Refiner. Open **プロンプトの重み付け (MOSS / Krea 2)** with the arrow and select **English** in **言語 / Language**. The heading changes to **Prompt Weighting (MOSS / Krea 2)**. The browser remembers the language for this WebUI address. Tick the box to the left of the heading.
2. Start with **Encoder Blend**, **Weight Strength** `1` and **Automatic emphasis** off. Enter `a portrait with a (blue ribbon:1.2) and (gold trim:1.1)`. At CFG above 1 you can also enter `(blur:0.8)` in the negative field.
3. Click **Check weighted terms**. Check both columns for the phrases and multipliers. The preview reads the current text without changing it. At CFG 1 Forge ignores the negative field.
4. Click **Generate**. In the image's generation info, look for **Neo Prompt Weighting** and **Neo Prompt Weighting Strength**. **Neo Prompt Weighting Status** explains a skipped or partial application. Token boundaries and competing extensions are checked during generation.

Hover over the checkbox, method selector, strength slider or other controls for help. The method help compares Encoder Blend, Token Scale and V-Scaling, including the models each one supports.

![English hover help comparing Encoder Blend, Token Scale and V-Scaling](docs/images/hover-help-en.png)

**Active** shows the checkbox for the next submission. Each job keeps its submitted controls. **Next launch** is the startup preference. The orange button saves that preference to `neo-prompt-weighting.json`. A fresh install starts off. Use **Cancel change** to undo a pending change. The live checkbox works immediately.

When you load recognized generation info for a successful run, Forge can restore the checkbox, automatic emphasis, method and strength. Unrelated or skipped results leave these controls alone. With older neutral results the method defaults to Encoder Blend. Check the prompt fields after pasting. If the whole metadata block remains there, replace it with just the prompt and put the negative text in its own field.

## Weights and methods

| Input | Effective weight at strength 1 |
|---|---|
| `(blue ribbon:1.2)` | 1.2 |
| `(blue ribbon:0.8)` | 0.8 |
| `(blue ribbon)` or `[blue ribbon]` | 1.1 or about 0.909 with Automatic emphasis on |
| `((blue ribbon:1.2))` | 1.32 with Automatic emphasis on |

Use finite, non-negative decimals. The slider runs from 0 to 2. It scales the distance from 1, with a floor of zero. For `(blue ribbon:1.2)`, strengths 0, 0.5, 1 and 2 give 1, 1.1, 1.2 and 1.4 respectively. **Strength 0** removes recognized markup and keeps the words neutral. **Checkbox off** passes the original input to Forge.

| Method | What happens to each marked token | Models |
|---|---|---|
| **Encoder Blend** · default | Moves the embedding relative to the empty input. A weight of 0 uses the empty embedding. | MOSS-Image, Krea 2 |
| **Token Scale** | Multiplies the text embedding. A weight of 0 sets that embedding to zero. | MOSS-Image, Krea 2 |
| **V-Scaling** | Scales the text Value projection in joint attention. A weight of 0 zeros that Value. | MOSS-Image only |

A zero weight can still influence neighboring tokens through context. It cannot guarantee that an object disappears.

## MOSS-Image comparison

![Two seeds, each showing plain red, V-Scaling, Token Scale and Encoder Blend](docs/images/moss-comparison.png)

Each row keeps the seed fixed. The baseline uses `red` with weighting off. The other columns use `(red:1.5)` at strength 1. The prompt describes a single red and blue striped beach ball on white. MOSS-QT v2, 640 × 640, DPM++ SDE, Beta, 8 steps, CFG 3, Shift 5 and the 8-step LoRA at 0.7 were held constant.

The first row shows a change in the red stripes. The second changes very little. “Red” is the share of all pixels where red is at least 90 and exceeds both other channels by at least 40 on an 8-bit scale. A larger weight does not guarantee more red or a change confined to one region. These examples were generated on a GPU with v0.4.0. In a separate v0.9.0 test on an RTX 5060 Ti, all three methods reproduced their v0.4.0 results pixel for pixel at 1088 × 1456 with seed 3426923810 and `(red eyes:1.2)`.

## Compatibility and troubleshooting

- Tested on two installations of Forge Neo 2.34 (`a8d7cd21`). **Krea 2 has CPU coverage only.** The checks use the Forge tokenizer, text processing and 12-layer output layout with a test transformer. Image generation and visual quality on Krea 2 are unverified.
- The PyTorch 2.15 fix was checked with Forge's MOSS and Krea 2 conditioning functions on the official 2.15.0 CPU build. The language selector and hover help were exercised in Windows Edge with Forge Neo and Forge Neo 2.
- **Standby** means another extension has priority for this job. Standard hako-mikan NegPiP can coexist on ordinary positive weights. A negative-weight operation or an active weighting fork such as flyfront takes priority. In that fork, turning off V-Scaling alone can leave basic weighting active. Check the next job's generation info.
- Use ordinary text. Forge handles img2img, references, Hires.fix, Refiner, JSON/BBOX layouts, prompt schedules, alternates, `AND`, `BREAK` and unsupported weights. Place LoRA tags in the positive field. A validation failure in either evaluated field sends both through native conditioning.
- If a token crosses a weight boundary, insert a space before adjacent punctuation. Try `(hero \(series\):1.2) , blue`. Escape literal parentheses as `\(` and `\)`.
- If V-Scaling is bypassed, try Encoder Blend. **Partial V-Scaling** means some earlier sampling passes already used the weights. For a clean comparison, start another job with the same seed.

For CPU regression tests, set `FORGE_NEO_SOURCE` to your Forge Neo root and run `python -B -m unittest discover -s tests -v` from the source directory using Forge's Python.

## License

The extension code is available under the [MIT License](LICENSE). The license covers no third-party software, model weights or example images.
