# Windows 部署（tr-manga-server）

> Windows 版启动包装为根目录 `manga-server.cmd`，自动切换 `.venv\Scripts\python.exe` / `venv\Scripts\python.exe` / `%USERPROFILE%\opt\venv-ml\Scripts\python.exe` / `py -3` / `python`，透传全部参数与退出码。

## 启动方式

```bat
REM 优先使用项目 venv
manga-server.cmd serve --config config.yaml

REM 指定 Python
set MANGA_SERVER_PYTHON=C:\path\to\python.exe
manga-server.cmd serve --config config.yaml
```

显存档位：`runtime.vram_profile` 为 `8+`，`config.yaml` 已示例。

## 任务计划（推荐）

以管理员身份运行 PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File deploy\windows\install-task.ps1 -Config "C:\path\to\manga-server\config.yaml"
# 自定义
powershell -ExecutionPolicy Bypass -File deploy\windows\install-task.ps1 -Config config.yaml -TaskName manga-server -Python "C:\path\to\venv\Scripts\python.exe"
```

脚本说明：

- 自动解析项目根目录（相对脚本 `..\..\`），支持 `-ProjectDir` 覆盖
- `-Config` 支持相对/绝对路径，内部转为绝对路径
- `-Python` 优先 `MANGA_SERVER_PYTHON`，其次项目 venv，再取 PATH
- 路径含空格时自动加引号，`Arguments` 为 `"manga-server" serve --config "config.yaml"`
- `WorkingDirectory` 固定为项目根目录，`AtStartup` 触发，`Highest` 权限
- 已存在同名任务时更新而非重复创建

验证（不实际注册）：

```powershell
$code = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path 'deploy\windows\install-task.ps1'), [ref]$null, [ref]$null)
if ($code) { Write-Host "ps parse ok: $($code.EndBlock.Statements.Count) statements" }
```

查看/停止：

```powershell
Get-ScheduledTask -TaskName manga-server
Get-ScheduledTaskInfo -TaskName manga-server
Stop-ScheduledTask -TaskName manga-server
Unregister-ScheduledTask -TaskName manga-server -Confirm:$false
Get-Process llama-server -ErrorAction SilentlyContinue
```

## NSSM 服务（备选）

```
Application: C:\manga-server\.venv\Scripts\python.exe
AppParameters: C:\manga-server\manga-server serve --config C:\manga-server\config.yaml
AppDirectory: C:\manga-server
Environment:
  CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\vXX.X
  ROCM_PATH=C:\Program Files\AMD\ROCm\X.X
  ORT_ROOT=C:\opt\ort
  MANGA_SERVER_VRAM_PROFILE=8+
  MANGA_SERVER_ORT_DEVICE=auto
```

建议环境变量写在服务配置中或直接写入 `config.yaml` 的 `runtime.cuda_home` / `ort_root` / `llama_bin`。

## 动态库与 DLL

- `manga_server/hardware.py` 会把 `llama-server.exe` 同目录、`CUDA_PATH`、`ROCM_PATH`、`ORT_ROOT` 的 `bin/lib/lib64` 加入子进程 `PATH` + `MANGA_SERVER_DLL_DIRS`
- ML worker 启动前执行 `os.add_dll_directory`（`tools/ml_worker.py` 顶部）
- `llama_manager` 为每个 `llama-server` 子进程注入同样环境
- `MANGA_SERVER_DLL_DIRS` 去重且保留现有 PATH

`doctor` 检查：

```powershell
.\manga-server.cmd doctor --config config.yaml
# 关注: library_dirs, cuda_home, rocm_home, ort_root, llama_commit, vram_policy, ml_worker
```

## 显存档位

| 项目 | 8+ |
|---|---|
| translator_vram_mib | 4300 |
| vram_budget_mib | 7600 |
| 默认上下文 | -c 8192 |
| ort_device 默认 | auto |

检测器 GPU 时额外扣 1200 MiB，`doctor` 的 `vram_policy` 会校验 `budget + reserve <= gpu_vram`。

## 重要提醒（Windows AMD 显存与 GPU 后端）

> **⚠️ Windows 8GB 显存误报为 4GB**
> `Win32_VideoController.AdapterRAM` 是 uint32，8GB 卡（如 RX 6600 XT 8GB / 6700 XT 8GB / 7600 8GB）会截断为 4095 MiB。`hardware.py` 读取注册表 `HKLM\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\...\HardwareInformation.qwMemorySize`（64位真实显存）并与 WMI 合并，截断时自动提示覆盖。
> 如 `doctor` 仍报 `4095MiB`，请立即覆盖：
> ```powershell
> $env:MANGA_SERVER_GPU_VRAM_MIB=8192
> .\manga-server.cmd doctor --config config.yaml
> # 永久
> setx MANGA_SERVER_GPU_VRAM_MIB 8192
> # 或 config.yaml: runtime.gpu_vram_mib: 8192, vram_profile: 8+
> ```
> `8+` 档预算：`min(7600, 8192-1200)=6400MiB`，可跑 `Murasaki 4B 4300MiB + -c 8192`。

> **⚠️ llama.cpp GPU 后端选择（Windows AMD 推荐 Vulkan）**
> 项目不附带 `llama-server.exe`，编译与放置由使用者负责。Windows AMD 支持：
> - **Vulkan 推荐**：安装 Vulkan SDK (`winget install KhronosGroup.VulkanSDK`) 并自行构建 Vulkan 版 `llama-server.exe` 放到 `bin/`，产物仅 `llama-server.exe`，依赖系统 `vulkan-1.dll`，性能 ~25-35 tok/s，且最稳定。
> - **HIP/ROCm 官方但 Windows 实验性**：需 HIP SDK 6.2（`hipcc.exe`），ROCm 5.7 只有运行时无编译器，编译易失败，且需携带 `amdhip64.dll` 等数十 MB。
> - **CPU 回退**：若两者均无，`-ngl 99` 失效，全跑 CPU 内存；需自行编译 CPU 版替换 `bin\llama-server.exe`。
> 验证 GPU 是否生效：`.\bin\llama-server.exe -m models\murasaki-4b\...gguf -c 512 -ngl 99 --host 127.0.0.1 --port 8888` 日志出现 `using Vulkan / offloaded 32/32 layers to GPU`。

> **⚠️ Python 版本**
> Windows 参考配置使用 Python 3.14.7 + `requirements.win.txt`（含 cp314 wheel）；Linux 参考配置使用 Python 3.11 + `requirements.linux.txt`。详见根目录 `README.md`。

## AMD / CPU Windows

- `rocm-smi` 不可用时 WMI+注册表回退并支持 `MANGA_SERVER_GPU_VRAM_MIB` 覆盖，8GB 卡如误报 4G 请按上方提醒覆盖为 8192
- `ort_device: cpu` 无需 CUDA/ROCm
- 安装 DirectML ORT 后 `ort_device: auto|dml` 可检测 `DmlExecutionProvider`，`auto` 不可用时回退 CPU
- Windows AMD 推荐 Vulkan 后端，HIP 为 Linux 主战场，详见上方提醒

## 路径与字体

- 配置相对路径以配置文件目录为基准，支持带空格/中文路径
- 字体回退：项目 `fonts/` → `%WINDIR%\Fonts` 微软雅黑/黑体，`model verify` 仍按 manifest 校验 Noto 字体

## 进程清理

停止服务后检查无残留：

```powershell
Get-Process llama-server -ErrorAction SilentlyContinue
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "*manga-server*" }
```

服务停止使用 `Terminate()` → 超时 `Kill()`，端口可重新绑定。

## 常见问题

- `llama_commit mismatch`: 期望 `cd2112d`，检查 `LLAMA_SERVER_BIN` / `runtime.llama_bin`
- DLL 缺失：`doctor` 查看 `library_dirs`，确认 `llama-server.exe` 同目录 `.dll` 存在
- 带空格路径失败：确认 `install-task.ps1` 生成的 `Arguments` 已加引号
