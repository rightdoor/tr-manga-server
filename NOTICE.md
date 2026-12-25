# tr-manga-server 第三方资源声明

本仓库仅包含服务端与 ML worker 的源码、配置和文档，**不分发任何第三方模型权重、字体文件或可执行二进制**。

使用前请自行获取并放置以下资源，并遵守各自上游许可：

| 资源类别 | 目录 | 许可与约束 |
|---|---|---|
| `comic-text-detector` | `models/comic-text-detector/` | Apache-2.0 |
| `hayai-ocr` | `models/hayai-ocr/` | Apache-2.0 |
| `murasaki-4b` | `models/murasaki-4b/` | CC BY-NC-SA 4.0（非商业、署名、相同方式共享） |
| `lama-manga` | `models/lama-manga/` | Apache-2.0 |
| `paddleocr-vl-manga`（可选） | `models/paddleocr-vl-manga/` | Apache-2.0 |
| `manga-ocr`（可选，代码未引用） | `models/manga-ocr/` | Apache-2.0 |
| 中日文字体（可选） | `fonts/` | 例如 OFL-1.1 的 Noto Sans CJK、LXGW 等，按字体自身许可 |
| `llama-server` | `bin/` | 来自 llama.cpp 上游，按上游许可自行编译或获取 |

`models.manifest.yaml` 提供目录结构、文件大小与 sha256 校验值，供 `manga-server model verify` 本地核对使用；不包含下载地址。

本项目代码采用 MIT 许可（见 `LICENSE`）。MIT 不限制使用方式，但下游使用者仍需单独遵守所选用第三方模型、字体与二进制的许可条款，尤其是 `murasaki-4b` 的非商业约束。
