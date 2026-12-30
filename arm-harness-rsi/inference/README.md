# 使用本地 Qwen 重新推理

下面的命令在 Windows x64 的 PowerShell 中运行，起始目录为仓库根目录。推理服务的依赖锁定到本次用过的 Windows Vulkan 预编译包。其他平台可以直接使用项目根目录的 Python 离线重放。

## 1. 准备模型

使用 Qwen 官方发布的 Q5_K_M 文件，约 1.20 GiB。已有相同文件时，把下面命令中的模型路径替换为它的位置即可。模型权重独立于代码发布。

```powershell
curl.exe -fL --retry 3 -o qwen.gguf https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/master/qwen2.5-1.5b-instruct-q5_k_m.gguf
Get-FileHash .\qwen.gguf -Algorithm SHA256
```

SHA-256 应为 `b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c`。也可以从 [Hugging Face 模型页](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) 获取同名文件。

## 2. 启动推理服务

实测使用 Node.js 24.19.0 和支持 Vulkan 的 RTX 4060 Ti。保持第一个终端运行。

```powershell
Set-Location inference
npm ci --ignore-scripts --omit=optional
node server.mjs ..\qwen.gguf vulkan 18312
```

完成加载后，服务在 `127.0.0.1:18312` 监听，并打印模型文件哈希、后端和 GPU 层数。本机推理使用 29 层 GPU 加速，温度为 0，种子为 42，上下文长度为 4096。关节动作请求将输出限定为四个带符号的两位整数，最多生成 12 个词元。程序在每次请求时复用相同的输入前缀。

## 3. 运行关节动作实验

回到仓库根目录，在第二个终端中执行以下命令。使用新的输出目录，便于保留发布版本的记录。

```powershell
Invoke-RestMethod http://127.0.0.1:18312/health
python -m pip install -r joint_control/requirements.txt
python joint_control/experiment.py --endpoint http://127.0.0.1:18312 --out runs/live
python joint_control/stability.py --endpoint http://127.0.0.1:18312 --archive runs/live --out runs/repetitions
python joint_control/diagnostics.py --data runs/live --out runs/live/diagnostics.json
python joint_control/verify_motion.py --data runs/live --out runs/live/audit.json
python joint_control/feedback_check.py --data runs/live --out runs/live/feedback_check.json
```

客户端会检查服务报告的模型权重哈希。主实验的请求日志与结果写入 `runs/live`，重复实验复用主实验的指令，将额外的改写请求和统计写入 `runs/repetitions`。主实验中途退出后可以在同一条命令末尾添加 `--resume`，从已有请求日志继续。运行完成后，可在服务终端按 Ctrl+C 停止服务。

## 4. 离线复核新日志

```powershell
python joint_control/experiment.py --archive runs/live --out runs/replay
Copy-Item -LiteralPath runs/live/commands.jsonl -Destination runs/repetitions/commands.jsonl
python joint_control/stability.py --archive runs/repetitions --out runs/replay
```

更换驱动、推理后端或硬件后，模型输出可能随之变化。重放检查会用本次实际记录的回答重建迭代过程，并与本次保存的成绩逐项比较。
