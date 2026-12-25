# tr-manga-server 更新日志

## 初始版本

- 无会话 HTTP API：文件上传与 TTL 暂存、OCR（`page` / `crop`，`hayai` 与 `paddleocr-vl-manga`）、翻译（`murasaki-4b`）、抹字与自动排版（`inpaint_only` / `inpaint_and_typeset` / `typeset_only`）、模型手动卸载与空闲自动卸载。
- 渲染支持 `output_format`（`png` / `jpeg` / `webp` / `original`）与 `quality`（`1–95`）；mask 始终为单通道灰度 PNG。
- 自动排版：气泡聚类、均衡换行/分列、中日文禁则、HarfBuzz 竖排整形、反色描边与倾斜文字贴回；OCR 整页按空白带拆分独立文字组。
- 按平台提供依赖锁定、配置文件与 systemd / Windows 任务计划部署脚本；模型、字体与 `llama-server` 由使用者自行准备。
- 代码采用 MIT 许可，第三方资源声明见 `NOTICE.md`。
