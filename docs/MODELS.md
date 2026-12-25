# 模型与字体清单

模型与字体的目录结构、精确大小与 sha256 校验值以仓库根目录 `models.manifest.yaml` 为准；可选模型位于该文件的 `optional_models` 节。本仓库不分发模型权重与字体文件，请按下列布局自行准备并遵守各自许可。

## 1. 运行时资源总览

| 资源 | 类型 | 放置位置 | 许可 |
|---|---|---|---|
| `comic-text-detector` | detector | `models/comic-text-detector/` | Apache-2.0 |
| `hayai-ocr` | ocr | `models/hayai-ocr/` | Apache-2.0 |
| `murasaki-4b` | translator | `models/murasaki-4b/` | CC-BY-NC-SA-4.0 |
| `lama-manga` | inpaint | `models/lama-manga/` | Apache-2.0 |
| 中日文字体 | font | `fonts/` | 按所选字体许可（如 OFL-1.1） |

运行链路使用 4 个必需模型：`comic-text-detector`、`hayai-ocr`、`murasaki-4b`、`lama-manga`；`paddleocr-vl-manga` 为可选 OCR VLM（请求 `model=paddle` 时启用）。

## 2. 目录树

按下列布局放到项目根目录（`paths.models` 对应 `models/`）：

```text
.
|-- models/
|   |-- comic-text-detector/
|   |   `-- comic-text-detector.onnx (90.3 MiB)
|   |-- hayai-ocr/
|   |   |-- hayai_prefill.onnx (577.5 MiB)
|   |   |-- hayai_decode.onnx (237.2 MiB)
|   |   |-- tokenizer.json (1.2 MiB)
|   |   |-- hayai_onnx_config.json (193 B)
|   |   `-- pos_embedding.npy (768.1 KiB)
|   |-- murasaki-4b/
|   |   `-- Murasaki-4B-v0.3.Q4_K_M.gguf (2.5 GiB)
|   |-- paddleocr-vl-manga/ (可选)
|   |   |-- PaddleOCR-VL-manga-Q4_K_M.gguf (286.3 MiB)
|   |   `-- mmproj-Q8_0.gguf (569.9 MiB)
|   `-- lama-manga/
|       `-- lama-manga.safetensors (194.9 MiB)
`-- fonts/
    |-- NotoSansCJKsc-Bold.otf (16.2 MiB)
    `-- NotoSansCJKsc-Regular.otf (15.7 MiB)
```

## 3. 必需模型明细

精确字节数与 sha256 见 `models.manifest.yaml`，用于本地校验放置的文件是否完整。

### `comic-text-detector`（detector，Apache-2.0）

- 放置目录：`models/comic-text-detector/`
- 文件：`comic-text-detector.onnx`（94669756 字节）

### `hayai-ocr`（ocr，Apache-2.0）

- 放置目录：`models/hayai-ocr/`
- 文件：`hayai_prefill.onnx`、`hayai_decode.onnx`、`tokenizer.json`、`hayai_onnx_config.json`、`pos_embedding.npy`

### `murasaki-4b`（translator，CC-BY-NC-SA-4.0）

- 放置目录：`models/murasaki-4b/`
- 文件：`Murasaki-4B-v0.3.Q4_K_M.gguf`（2716068864 字节）

### `lama-manga`（inpaint，Apache-2.0）

- 放置目录：`models/lama-manga/`
- 文件：`lama-manga.safetensors`（204332996 字节）

## 4. 字体（可选）

- 把任意一个覆盖中日文的 `.ttf` / `.ttc` / `.otf` 放到 `fonts/`，服务端按文件名排序取第一个作为渲染字体。
- 不放则回退系统字体（Windows 微软雅黑，Linux Noto CJK）。
- 可用 `paths.font_bold` / `paths.font_regular` 或环境变量 `MANGA_SERVER_FONT_BOLD` / `MANGA_SERVER_FONT_REGULAR` 覆盖。
- 只有 `inpaint_and_typeset` / `typeset_only` 需要字体；`inpaint_only` 不需要。
- 字体文件被 `.gitignore` 忽略，`fonts/README.txt` 保留说明。

## 5. 校验与查看命令

```bash
./manga-server model list --config config.yaml
./manga-server model verify --config config.yaml
./manga-server model tree
./manga-server model verify --config config.yaml --no-hash
./manga-server model verify --config config.yaml --all
./manga-server doctor --config config.yaml
```

- `model list`：列出必需与可选模型、必需状态与配置解析后的路径。
- `model verify`：默认逐个检查必需模型的存在性、精确字节大小、sha256；`--all` 同时校验可选模型；失败返回非 0。
- `model tree`：按 `models.manifest.yaml` 输出模型目录树和精确文件大小。
- `doctor`：检查 manifest 文件存在性与大小、字体、Python/worker/llama、CUDA/ORT 目录、库路径、显存档位策略，并启动 ML worker 自检。

## 6. 可选模型

位于 `models.manifest.yaml` 的 `optional_models` 节，默认 `model verify` 不要求它们存在，`doctor` 也不检查；以 `--all` 校验。

### `manga-ocr`（ocr，Apache-2.0）

- 放置目录：`models/manga-ocr/`；当前服务端运行链路不加载。

### `paddleocr-vl-manga`（ocr，Apache-2.0）

- 放置目录：`models/paddleocr-vl-manga/`；请求 `model=paddle` 时通过 `llama-server` + mmproj 启用。

## 7. 许可提示

- `comic-text-detector`、`hayai-ocr`、`lama-manga` 与 `paddleocr-vl-manga` 为 Apache-2.0；字体按各自许可（如 OFL-1.1）。
- 翻译模型 `murasaki-4b` 为 **CC BY-NC-SA 4.0**，仅限非商业用途并需署名、相同方式共享。
- 与 CC BY-NC-SA 模型组合使用时，整体使用仍受其非商业约束；详见 `NOTICE.md`。
