# tr-manga-server

无会话（stateless）的漫画基于自部署翻译模型的服务：提供 HTTP API 完成 OCR、翻译、抹字与自动排版，配套桌面客户端使用。项目定位为个人学习与技术交流，采用 MIT 许可（见 `LICENSE`）。

服务端不保存 session / revision / artifact / SSE 事件；客户端自行维护运行期间的选区 Region、OCR blocks 与译文 units。服务端负责模型加载/卸载、空闲自动卸载、一次性计算以及带 TTL 的文件暂存。

- HTTP API 文档：[`docs/API.md`](docs/API.md)
- 模型与字体放置说明：[`docs/MODELS.md`](docs/MODELS.md)
- 第三方资源与许可声明：[`NOTICE.md`](NOTICE.md)

本仓库**不包含任何模型权重、字体文件或 `llama-server` 二进制**。使用前请按 `docs/MODELS.md` 自行准备并遵守各自上游许可。

> ***直接整页翻译会出现以下问题：存在部分细节在抹图时会丢失，以及部分艺术字体没能够正常识别。***    
如果需要精准翻译，需要人工进行选区，框选出翻译内容来解决。

客户端项目：[tr-manga-client](https://github.com/rightdoor/tr-manga-client)

## 已适配模型

| 模型 | 角色 | 许可 | 说明 |
|---|---|---|---|
| `comic-text-detector` | 文本检测 | Apache-2.0 | `page` 模式出框、阅读顺序与 mask |
| `hayai-ocr` | OCR（默认） | Apache-2.0 | CPU ONNX，检测器出框后批量识别 |
| `paddleocr-vl-manga` | OCR（可选，`model=paddle`） | Apache-2.0 | VLM，`llama-server` + mmproj 托管 |
| `murasaki-4b` | 翻译 | CC BY-NC-SA 4.0 | `llama-server` 托管，日译中；非商业约束 |
| `lama-manga` | 抹字（inpaint） | Apache-2.0 | 按 mask 修复原图文字区域 |
| `manga-ocr` | 可选（代码未引用） | Apache-2.0 | 清单保留，运行链路不加载 |

字体为可选项，支持覆盖中日文的 `.ttf` / `.ttc` / `.otf`（如 OFL-1.1 的 Noto Sans CJK、LXGW 系列），详情见 `docs/MODELS.md`。

## 参考环境与配置

以下为已验证过的参考组合，其他相近硬件与 Python 版本也可按需调整依赖与配置：

| 项目 | Windows 参考配置 | Linux 参考配置 |
|---|---|---|
| GPU | AMD Radeon RX 6600 XT 8GB | NVIDIA Tesla P4 8GB |
| Python | 3.14 | 3.11 |
| llama.cpp 后端 | Vulkan（`bin/llama-server.exe`） | CUDA（`bin/llama-server`） |
| llama.cpp 版本 | commit `cd2112d` | commit `cd2112d` |
| ONNX Runtime | `onnxruntime-directml`（DirectML 用 AMD GPU） | `onnxruntime` 1.20.1（CPU）或 `onnxruntime-gpu`（CUDA） |
| 依赖锁定 | `requirements.win.txt` | `requirements.linux.txt` |
| 配置文件 | `config.yaml` | `config.linux.yaml` |
| 字体 | `fonts/` 第一个字体，否则系统字体 | 同左（`fonts/` 优先，回退 Noto） |
| 竖排整形 | `uharfbuzz==0.57.0`（`vert`/`vrt2` + `RasterDraw`） | 未装 `uharfbuzz` 时回退 Unicode 竖排标点映射；装上后行为一致 |

Windows 与 Linux 使用同一上游 llama.cpp commit，区别仅在编译出的 GPU 后端（Vulkan / CUDA）。

## 工作流程

1. 准备依赖、模型文件与 `llama-server` 二进制（见下节），启动服务。
2. `POST /v1/files` 上传原图，得到 `file_id`。
3. `POST /v1/ocr` 对图片做整页（`page`）或单框（`crop`）识别，得到 `blocks[].bbox` 与 mask URL。
4. `POST /v1/translate` 批量翻译 `blocks[].text`，得到 `units[].tgt`。
5. `POST /v1/render` 执行抹字与排版（可通过 `output_format` / `quality` 选择成图格式与质量），得到成图 `url`。
6. `GET /v1/files/{file_id}` 下载成图；任务结束后可调用 `POST /v1/models/unload` 释放显存。

完整字段、错误码与限制见 [`docs/API.md`](docs/API.md)。

## 快速开始

安装依赖（以 Windows 与 Linux 参考配置为例）：

```powershell
pip install -r requirements.win.txt
```

```bash
pip install -r requirements.linux.txt
```

将模型放到 `models/`、将自编译或自行获取的 `llama-server` 放到 `bin/`，然后启动服务：

```powershell
python -m manga_server serve --config config.yaml
```

```bash
python -m manga_server serve --config config.linux.yaml
```

也可用根目录启动器：`manga-server.cmd serve --config config.yaml`（Windows）或 `./manga-server serve --config config.linux.yaml`（Linux）。健康检查：

```bash
curl http://127.0.0.1:8080/healthz
```

模型路径、大小与 sha256 可用 `manga-server model verify --config config.yaml` 校验；`manga-server doctor --config config.yaml` 检查运行环境。

## 依赖文件说明

| 文件 | 用途 |
|---|---|
| `requirements.win.txt` | Windows 参考配置锁定 |
| `requirements.linux.txt` | Linux 参考配置锁定 |
| `requirements.ort-cpu.txt` | 跨平台 CPU ONNX Runtime |
| `requirements.ort-gpu.txt` | NVIDIA CUDA ONNX Runtime |
| `requirements.ort-dml.txt` | Windows AMD DirectML ONNX Runtime（替代 `onnxruntime`） |
| `requirements.base.txt` | 基础 Python 包 |
| `requirements.txt` | 平台入口：默认引用 Windows 锁定 |

## 并行与并发限制

| 项 | 当前限制 | 说明 |
|---|---|---|
| `llama-server` 实例 | 每实例 `-np 1` | 翻译逐段串行；PaddleOCR 逐 crop 串行 |
| llama 实例数 | 2 个（`murasaki-4b`、`paddleocr-vl-manga`） | 共享 `vram_budget_mib`（默认 6400），LRU 驱逐；同一时刻只处理一个模型任务 |
| ML worker | 单进程、全局锁 | detector / hayai / lama 调用串行，一次一个任务；排队与执行共享 `worker_timeout_seconds`（默认 300 秒），超时不重放已发送命令 |
| HTTP 连接 | `server.max_connections`（默认 64） | 业务请求可并发进入，但模型计算仍串行 |
| 大请求体 | `limits.max_large_bodies`（默认 2） | 超过 `limits.large_body_threshold_mb`（默认 8 MiB）的请求体按槽位排队 |
| 整页 OCR | detector 1 次 + hayai batch 16 / paddle 顺序逐 crop | 单页内部不并行 |
| 翻译 | 单次最多 100 段 | 段间顺序调用 llama-server |
| 空闲自动卸载 | 300 秒（`idle_unload_seconds`） | 业务活动停止后卸载全部模型 |
| llama 空闲回收 | 600 秒（`idle_ttl_seconds`） | 作为后备 |
| 文件暂存 | 3600 秒（`file_ttl_seconds`） | 过期清理，0 表示禁用 |

## 文件暂存

上传图、OCR mask、渲染成图等文件只暂存，不长期保存：超过 `runtime.file_ttl_seconds`（默认 3600 秒）后由后台清理。本地路径导入会复制到 `data/files/imports/{file_id}/`；清理只删除 `data/files` 内的托管文件，不删除用户原文件。客户端应在几分钟内完成 upload → ocr → translate → render → download；重要结果及时下载。`GET /v1/capabilities` 返回 `file_ttl_seconds`，客户端据此决定缓存与重传策略（`0` 表示禁用清理）。

## 字体（可选）

- 把任意一个覆盖中日文的 `.ttf` / `.ttc` / `.otf` 放入 `fonts/`，服务端按文件名排序取第一个；不放则回退系统字体。
- 字体文件不进入 git（`fonts/*` 被忽略，仅 `fonts/README.txt` 跟踪）。
- 只有 `inpaint_and_typeset` / `typeset_only` 需要字体；`inpaint_only` 不需要。

## 自动排版（`inpaint_and_typeset` / `typeset_only`）

- 纯自动，无人工校对；`items` 仍按输入 translation id 逐条返回。
- 流程：气泡聚类（同行多行/竖排多列合并）→ 气泡内部区域估计（原图/抹字底图连通域，失败回退 bbox+8%）→ 均衡换行/均衡分列 → 中日文禁则 → 字号二分搜索（最大 200，最小 10）→ 溢出回退（标准 1.15 → 紧凑 1.05 → 气泡扩展 → 最小字号，仍不行标 `text overflow`）。
- `typeset_only` 直接在原图上排版，不执行抹字；`constrain=true` 时每个 translation 独立排版并限制在各自 bbox 内，建议传 JSON boolean。
- 绘制：背景中位亮度决定黑白字色，1–2px 反色描边；竖排使用 HarfBuzz `vert`/`vrt2` 与 `RasterDraw` 字形；`bbox.angle` 非零时按顺时针旋转文字层贴回。
- 代码：`tools/typeset_layout.py`（布局/聚类/气泡/整形）、`tools/typeset_engine.py`（Pillow 渲染）、`tools/ml_worker.py`（调用 Typesetter）。
- 验收：`test/accept_typeset.py` 对测试图跑 OCR → 翻译 → 渲染并输出对比图/指标；`test/test_unit.py` 覆盖聚类、禁则、均衡换行、竖排分列与 HarfBuzz 整形。

## OCR 框内空白拆分

- `POST /v1/ocr` 的 `page` 模式会在检测器出框后、OCR 前检查文本 mask：同一气泡内被明显空白带分开的两组独立文字会拆成多个独立 block，各自 OCR、翻译、排版；单列尾巴、竖排多列自然错落与单行装饰性间距不拆。
- 代码在 `tools/box_split.py`；响应字段不变，但 `blocks` 数量、`bbox`、`id`、`order` 随拆分变化。`crop` 模式不拆分。
- 排版聚类阈值同步收紧，拆分后的块不会被重新合并；详见 `docs/API.md` 6.1。

## 测试

```powershell
python test\test_unit.py
python test\test_stateless_api.py
```

集成测试需先启动服务，并使用 `test/pictures/01.jpeg` 等自备测试图；可通过环境变量 `MANGA_TEST_PIC` 指定单张测试图片路径。

```powershell
python test\accept_typeset.py
```

## 目录结构

```text
manga_server/        服务端（HTTP、模型统筹、OCR/翻译/渲染、存储）
tools/               ML worker 与 ONNX 推理
test/                单元测试与集成验收测试
docs/                API 文档与模型说明
deploy/              Windows / Linux 部署脚本
models/ bin/ data/   自备资产与运行时数据（不进入 git）
LICENSE              MIT 许可
NOTICE.md            第三方资源与许可声明
```
