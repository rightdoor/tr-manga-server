# Linux systemd 部署（tr-manga-server）

> Linux 版启动器为根目录 `manga-server`，自动切换到 `.venv/bin/python` / `venv/bin/python` / `~/opt/venv-ml/bin/python`。

## 模板说明

- `manga-server.service` 为占位符模板，不含个人路径：`@PROJECT_DIR@`、`@PYTHON_BIN@`、`@CONFIG_PATH@`。
- `WantedBy=default.target` 适用于用户级 systemd；系统级改用 `multi-user.target` 并补充 `User=`/`Group=`。
- 仅设置 `PYTHONUNBUFFERED=1`，CUDA/ROCm/ORT/llama 路径由 `config.yaml` 与自动发现处理，无需手写 `LD_LIBRARY_PATH`。

## 用户级安装

```bash
chmod +x manga-server deploy/systemd/install.sh
./deploy/systemd/install.sh config.yaml
systemctl --user daemon-reload
systemctl --user enable --now manga-server
systemctl --user status manga-server
journalctl --user -u manga-server -f
```

脚本逻辑：

- 解析 `PROJECT_DIR` 为仓库根目录
- `MANGA_SERVER_PYTHON` > `.venv/bin/python` > `venv/bin/python` > `~/opt/venv-ml/bin/python` > `python3`
- `CONFIG_PATH` 默认为 `$PROJECT_DIR/config.yaml`，支持相对路径
- 渲染到 `${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/manga-server.service`，并校验无 `@` 残留

验证渲染：

```bash
XDG_CONFIG_HOME=/tmp/manga-systemd-test ./deploy/systemd/install.sh config.yaml
cat /tmp/manga-systemd-test/systemd/user/manga-server.service
grep -n "@" /tmp/manga-systemd-test/systemd/user/manga-server.service || echo "no placeholder"
```

## 系统级安装

```bash
XDG_CONFIG_HOME=/tmp/manga-systemd-test ./deploy/systemd/install.sh /opt/manga-server/config.yaml
sudo cp /tmp/manga-systemd-test/systemd/user/manga-server.service /etc/systemd/system/manga-server.service
sudo systemctl daemon-reload
sudo systemctl enable --now manga-server
```

## 环境变量

systemd 用户级 unit 不继承交互式 `.bashrc`，如需自定义：

- 在 unit 添加 `Environment=CUDA_HOME=/opt/cuda`、`Environment=ROCM_PATH=/opt/rocm` 等
- 或使用 `EnvironmentFile=-/opt/manga-server/.env`

推荐在 `config.yaml` 配置 `runtime.cuda_home` / `runtime.ort_root` / `runtime.llama_bin`。

## 显存档位

- 配置 `runtime.vram_profile: 8+`：`translator_vram_mib=4300`, `vram_budget_mib=7600`, `-c 8192`, `ort_device=auto`
- 检测器 GPU 时额外扣 1200 MiB 预留，`doctor` 的 `vram_policy` 校验该策略

## 停止与清理

```bash
systemctl --user stop manga-server
ps -ef | grep -E 'llama-server|ml_worker' | grep -v grep
```

`SIGINT`/`SIGTERM` 会优雅停止，清理 `llama-server` 与 ML worker 子进程。

## 常见问题

- `libllama-server-impl.so` 缺失：确保 `llama-server` 同目录共享库存在，`manga-server` 会自动注入 `LD_LIBRARY_PATH`
- `llama_commit mismatch`：期望 `cd2112da81ab533ee19315bb1dc94c128f368a44`，检查 `LLAMA_SERVER_BIN` / `runtime.llama_bin`
- 路径含空格/中文：`install.sh` 已转义 `|` 与 `\`，`ExecStart` 引号由 systemd 处理，建议使用绝对路径
