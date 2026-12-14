# DINOv2 SALAD TensorRT

このドキュメントでは、DINOv2 SALADをONNX経由でTensorRT実行する手順を説明します。
変換プログラムは固定shapeのONNXを生成し、C++デモがTensorRT engineで画像のglobal descriptorを計算します。

## 構成

- `tools/export_onnx.py`: DINOv2 + SALADの単一ONNX変換
- `cpp/onnx_to_engine.cpp`: ONNXからTensorRT engine（既定はFP16）への変換
- `cpp/salad_trt_demo.cpp`: TensorRT 10 + OpenCVの推論デモ
- `cpp/CMakeLists.txt`: C++デモのビルド設定

ONNXの入力は`image` `[B, 3, H, W]`（ImageNetの平均・標準偏差で正規化したRGB）、出力は`descriptor` `[B, D]`です。
descriptorはL2正規化済みで、次元`D`は`clusters × cluster_dim + token_dim`です（`dino_salad`は64 × 128 + 256 = 8448）。
入力サイズに合わせたDINOv2の位置埋め込みは変換時に計算して定数にしているため、ONNXにresize処理は含まれません。

## 必要環境

- CUDA
- CUDA-capable NVIDIA GPU
- TensorRT 10
- OpenCV
- Python環境（リポジトリの`.venv`を想定）
- `onnx`、`onnxscript`

依存パッケージをインストールします。

```bash
uv sync
```

`pyproject.toml`にはONNX変換に必要なパッケージだけを入れています。学習と評価には従来どおり`environment.yml`を使用してください。

## ONNX変換

リポジトリルートで実行します。

```bash
.venv/bin/python tools/export_onnx.py \
  --ckpt weights/dino_salad.ckpt \
  --height 322 \
  --width 322 \
  --out weights/onnx
```

生成物:

- `weights/onnx/dino_salad.onnx`

`--ckpt`を省略すると、`hubconf.py`と同じURLから`dino_salad.ckpt`をダウンロードします。
READMEの`dino_salad_512_32`、`dino_salad_2048_64`も同じ手順で変換できます。backbone、cluster数、各次元はcheckpointから自動で判定します。
ONNXのファイル名はcheckpoint名になります。変更する場合は`--name`を指定してください。

DINOv2のモデル定義は`torch.hub`で`facebookresearch/dinov2`から取得するため、初回はネットワーク接続が必要です。
DINOv2の事前学習重みはSALADのcheckpointに含まれているため、別途ダウンロードしません。

変換前に、変換用モデルと元のPyTorchモデルの出力を乱数入力で比較し、一致しない場合は変換を中止します。
比較を省略する場合は`--skip-check`を指定してください。

`--height`と`--width`は14の倍数です。既定値はREADMEの評価と同じ322x322です。
`--batch`でengineの固定batch数を指定できます。入力画像サイズ、batch数を変更した場合は、ONNXとTensorRT engineを再生成してください。

## C++デモのビルド

```bash
cmake -S cpp -B build/tensorrt -DCMAKE_BUILD_TYPE=Release
cmake --build build/tensorrt -j
```

標準的なシステムパス以外にTensorRTをインストールしている場合は、`-DTENSORRT_ROOT=/path/to/TensorRT`を指定してください。
CMakeの`TENSORRT_INCLUDE_DIR`、`NVINFER_LIB`、`NVONNX_LIB`を個別に指定することもできます。

`onnx_to_engine`はTensorRTのONNX parserとbuilderを直接呼び出すため、`trtexec`は不要です。
engine生成時にはCUDA-capable GPUが必要です。

## FP16 engine生成

C++デモをビルドした後、`onnx_to_engine`を使って単一engineを生成します。

```bash
build/tensorrt/onnx_to_engine \
  weights/onnx/dino_salad.onnx \
  weights/onnx/dino_salad_fp16.engine
```

第3引数に`fp32`を指定するとFP32 engineを生成します。FP16 engineとの精度比較に使えます。

```bash
build/tensorrt/onnx_to_engine \
  weights/onnx/dino_salad.onnx \
  weights/onnx/dino_salad_fp32.engine \
  fp32
```

FP16 engineでも、LayerNormはTensorRTの既定どおりFP32で計算されます（opset 17以上の`LayerNormalization`として出力しています）。
SALADのSinkhornの`logsumexp`とL2正規化は、FP16でoverflowしない計算に置き換えています。

## 推論デモ

```bash
build/tensorrt/salad_trt_demo \
  weights/onnx/dino_salad_fp16.engine \
  query.jpg database0.jpg database1.jpg database2.jpg \
  -o descriptors.npy
```

引数は次のとおりです。

```text
salad_trt_demo <dino_salad.engine> <image> [image ...] [-r repetitions] [-o descriptors.npy]
```

入力サイズとbatch数はengineから読み取ります。
画像はeval.pyと同じ前処理（`T.Resize`のbilinear resize、`T.ToTensor`、ImageNet正規化）をC++で行います。
resizeはPILの`Image.resize(..., Image.BILINEAR)`と同じ計算（縮小時のantialiasを含む）を実装しているため、OpenCVとPILが同じJPEGデコード結果を返す環境では、ネットワーク入力がPythonの評価コードと一致します。

2枚以上の画像を渡すと、1枚目をクエリとして、他の画像とのcosine類似度を高い順に表示します。
`-o`を指定すると、全画像のdescriptorを`float32`の`[N, D]`配列としてNumPyの`.npy`形式で保存します。順番はコマンドラインの画像の順です。

推論はwarm-upを1回行った後、最初のbatchをデフォルト10回実行し、平均値を`inference average`（batch全体）と`inference per image`（batch数で割った値）として表示します。
画像の読み込みと前処理は平均値に含みません。ホストとGPUの間のコピーは含みます。`-r`で反復回数を変更できます。
画像数がbatch数の倍数でない場合、最後のbatchの空きは最後の画像で埋めます。

## 注意事項

- ONNXとengineは固定shapeです。別の入力サイズやbatch数で使う場合は、ONNXから再生成してください。
- C++デモはTensorRT 10のI/O tensor APIを使用しています。
- engineのI/OがFP16の場合も、C++デモがホスト側のFP32データと自動変換します。
- TensorRT 10.16以降では`BuilderFlag::kFP16`がdeprecatedですが、引き続き使用できます。
