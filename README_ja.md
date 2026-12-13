# ![Prompt Weighting for Forge Neo](docs/images/title.svg)

[English](README.md) · **v0.9.1** · Forge Neo **txt2img**

MOSS-Image と Krea 2 で、文章の一部だけに重みを付けられます。たとえば青いリボンを強調したいときは `a portrait with a (blue ribbon:1.2)`、控えめにしたいときは `(blue ribbon:0.8)` と書きます。生成前に語句ごとの倍率を確認できます。

![左の生成用チェックと次回起動用のボタンがある初期版の画面](docs/images/original-panel.png)

*上は2つのスイッチの位置が分かる初期版です。現在の操作は[最初の1枚](#最初の1枚)を参照してください。*

v0.9.1 では、PyTorch 2.15 で Forge Neo 本体の条件付けを他の拡張との競合として誤検出する問題を修正しました。日本語・英語の切り替えと、設定欄にマウスを置くと開くヘルプも追加しました。

## 導入

Forge Neo 本体と、内蔵の MOSS-Image または Krea 2 で生成するためのモデル一式を用意してください。拡張は本体の Python とローカルのトークナイザーを使用します。追加パッケージの導入や拡張によるモデルのダウンロードはありません。

**ZIP で導入する場合**　[リリースページ](https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting/releases/tag/v0.9.1)から拡張の ZIP をダウンロードします。Forge Neo を終了し、`Forge-Neo-Prompt-Weighting-v0.9.1.zip` を展開します。中の `forge-neo-prompt-weighting` フォルダーを `extensions` に入れて起動します。`extensions/forge-neo-prompt-weighting/scripts/neo_prompt_weighting_extension.py` があることを確認してください。フォルダーの二重配置や旧版との重複に注意してください。

**GitHub から導入する場合**　[リポジトリ](https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting)の URL を使います。**Extensions → Install from URL** に次の URL を貼り付け、**Install** を押して Forge Neo を再起動します。

```text
https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting.git
```

Git で手動導入する場合は、Forge Neo の `extensions` フォルダーで実行します。

```sh
git clone https://github.com/ukr8b3g-cmyk/Forge-Neo-Prompt-Weighting.git forge-neo-prompt-weighting
```

Git 版を更新するときはローカルの変更がないことを確かめ、拡張フォルダーで `git pull --ff-only` を実行します。ZIP 版では旧フォルダーを `extensions` の外に退避してから新しいものに入れ替えます。更新後は本体を再起動してください。起動時の設定は Forge Neo のデータフォルダーに保存されます。

## 最初の1枚

1. **txt2img** でモデルを選び、参照画像モード、Hires.fix、Refiner をオフにします。**プロンプトの重み付け (MOSS / Krea 2)** の左にチェックを入れ、右端の矢印で設定を開きます。パネル先頭の **言語 / Language** で日本語または English を選べます。選んだ言語は、この WebUI のアドレスごとにブラウザーへ保存されます。
2. **方式**は **Encoder Blend**、**重みの強度**は `1`、**自動強調**はオフで始めます。プロンプトに `a portrait with a (blue ribbon:1.2) and (gold trim:1.1)` を入力します。CFG が 1 より大きければ、ネガティブ欄に `(blur:0.8)` も試せます。
3. **重み付きの語句を確認**を押すと、左右の欄に語句と倍率が表示されます。入力文は変わりません。CFG 1 では Forge Neo がネガティブ欄を使わないため、**CFG 1 では使用しません**と表示されます。
4. **Generate** を押します。実際に使われた方式と強度は、画像の生成情報の **Neo Prompt Weighting** と **Neo Prompt Weighting Strength** で確認できます。生成時にトークンの境界や他の拡張との競合を調べ、適用を見送った場合や途中まで適用した場合は **Neo Prompt Weighting Status** に理由を記録します。

チェック、方式、強度などの項目そのものにマウスを置くとヘルプが開きます。方式のヘルプでは Encoder Blend、Token Scale、V-Scaling の違いと対応モデルを確認できます。

![Encoder Blend、Token Scale、V-Scaling を比較する日本語ヘルプ](docs/images/hover-help-ja.png)

**現在**は次の送信で使うチェックの状態です。予約済みのジョブは送信時の設定を保ちます。**次回起動**は次回起動時の初期値です。オレンジ色のボタンで `neo-prompt-weighting.json` に保存し、**変更を取り消す**で元に戻せます。新規導入時の初期値はオフです。左のチェックはすぐに切り替えられます。

適用に成功した画像の生成情報を読み込むと、有効チェック、自動強調、方式、強度を復元できます。情報のない画像やスキップされた結果では、この4項目を維持します。旧版で方式が記録されていない等倍の結果は Encoder Blend に戻ります。貼り付け後、入力欄に生成情報が丸ごと残ったら、本文とネガティブの文章だけをそれぞれの欄に入れてください。

## 書き方と方式

| 入力例 | 強度 1 での倍率 |
|---|---|
| `(青いリボン:1.2)` | 1.2 倍 |
| `(青いリボン:0.8)` | 0.8 倍 |
| `(青いリボン)` と `[青いリボン]` | 自動強調オンで 1.1 倍と約 0.909 倍 |
| `((青いリボン:1.2))` | 自動強調オンで 1.32 倍 |

重みは 0 以上の有限の数値を十進表記で指定します。スライダーは 0〜2 で、等倍からの差を調節し、計算結果が負なら 0 にします。`(青いリボン:1.2)` の場合、強度が 0、0.5、1、2 なら倍率は順に 1、1.1、1.2、1.4 です。**強度 0** では認識した重み構文を外し、本文を等倍で使います。**左のチェックをオフ**にすると元の入力をそのまま Forge Neo に渡します。

| Method | 語句ごとの処理 | 対象 |
|---|---|---|
| **Encoder Blend**（初期値） | 空の入力との差を伸縮します。重み 0 では空の入力の埋め込みを使います。 | MOSS-Image、Krea 2 |
| **Token Scale** | 語句の埋め込みに倍率を掛けます。重み 0 でその埋め込みがゼロになります。 | MOSS-Image、Krea 2 |
| **V-Scaling** | 画像と文章を合わせて処理する際に、文章側の Value に倍率を掛けます。重み 0 で対象の Value がゼロになります。 | MOSS-Image のみ |

重み 0 でも前後の語句に文脈が残るため、対象物が必ず消えるとは限りません。

## MOSS-Image の比較

![各段でシードを固定し、平文、V-Scaling、Token Scale、Encoder Blend の順に表示](docs/images/moss-comparison.png)

白い背景に赤と青の縞模様のビーチボールを置き、各段でシードを固定しました。左端は平文の `red` でチェックをオフ、残りの3列は `(red:1.5)`、強度 1 です。MOSS-QT v2、640 × 640、DPM++ SDE、Beta、8ステップ、CFG 3、Shift 5、8ステップ用 LoRA 0.7 を共通にしました。

上段は赤い帯に差が出ます。下段の差はわずかです。画像中の「Red」は、8ビットの赤成分が90以上で、緑・青のそれぞれより40以上大きい画素の割合です。倍率を上げても赤が増えるとは限らず、ほかの部分も変わることがあります。この作例は v0.4.0 で実 GPU 生成しました。別途 v0.9.0 を RTX 5060 Ti で検証し、1088 × 1456、シード 3426923810、`(red eyes:1.2)` の3方式すべてで、対応する v0.4.0 の画像と全画素が一致しました。

## 互換性と困ったとき

- Forge Neo 2.34（`a8d7cd21`）の2つの導入環境で検証しました。**Krea 2 は CPU 検証のみです。** 本体のトークナイザー、文章処理、12層の出力整形を使い、Transformer 部分をテスト用に置き換えました。Krea 2 の実画像生成と画質は未検証です。
- PyTorch 2.15 対応は、公式 2.15.0 CPU 版で Forge 本体の MOSS と Krea 2 の条件付け関数を使って確認しました。日英切り替えとヘルプは、Windows の Forge Neo と Forge Neo 2 を Edge で操作して確認しました。
- **Standby** が出たら、その生成ではほかの拡張が優先されています。通常版（hako-mikan）の NegPiP は正の重みだけなら併用できます。負の重みを処理中の場合や、flyfront 版などの重み処理が動く場合はそちらが優先です。flyfront 版は V-Scaling だけをオフにしても基本処理が残る場合があります。切り替え後は次の画像の生成情報を確認してください。
- 通常の文章で使ってください。img2img、参照画像、Hires.fix、Refiner、JSON/BBOX、途中切り替え、交互指定、`AND`、`BREAK`、非対応の重みは Forge Neo に任せます。LoRA タグはポジティブ欄に置きます。評価対象の片方の欄で検証に失敗した場合、両方を標準処理に戻します。
- **a token crosses a weight boundary** が出たら、隣の句読点との間に空白を入れます。例は `(hero \(series\):1.2) , blue` です。文字としての丸括弧は `\(` と `\)` で書けます。
- V-Scaling がスキップされた場合は Encoder Blend を試してください。**Partial V-Scaling** は途中まで適用されたことを示します。比較するときは同じシードで改めて生成してください。

CPU 回帰テストは環境変数 `FORGE_NEO_SOURCE` に Forge Neo のルートを指定し、本体の Python でソースのルートから `python -B -m unittest discover -s tests -v` を実行します。

## ライセンス

拡張のコードは [MIT ライセンス](LICENSE) です。第三者のソフトウェア、モデルの重み、作例画像はこのライセンスの対象外です。
