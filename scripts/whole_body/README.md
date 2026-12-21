# Go2 + Z1 M2.5 Linux 启动

使用独立的 whole-body-mpc 工作树。需要 Linux x86-64、Python 3.11 及其 venv 和开发头文件、git、g++、Eigen3、Boost 开发头文件，以及已有的 **Isaac Sim 4.5 兼容 Isaac Lab** 环境和图形驱动。Isaac 侧需要 NumPy、SciPy 和 Torch。不要共用正在训练的目录或改动其环境。此版本的 SAC、MPC 和 PhysX 使用 CPU，Kit 初始化仍可能需要 GPU。脚本不配置驱动、不安装系统包、不访问远程计算节点。

在独立工作树根目录执行。把 ISAAC_PY 设为机器上能直接 import isaaclab.app 的 Python 解释器绝对路径。使用已有 Isaac Lab 环境所需的环境变量启动 shell。不要把 MPC 库目录添加到 Isaac 的 LD_LIBRARY_PATH。

```bash
export ISAAC_PY=/absolute/path/to/isaaclab/bin/python
bash scripts/whole_body/train.sh run --out artifacts/m25/first \
    --lanes 4 --epochs 3 --period 1 --save-every 1 --benchmark --tensorboard
```

run 先部署，再执行检查和训练。部署会在 artifacts/m25-linux 下新建专用 Python 3.11 venv，下载固定提交的 MPCHive 和 EigenIPC，编译扩展并记录 pip freeze。需要访问 GitHub、PyPI 及 PyTorch CPU 源。遵循各上游许可证。可单独调用下列子命令。

```bash
bash scripts/whole_body/train.sh deploy
bash scripts/whole_body/train.sh native
bash scripts/whole_body/train.sh check
# Optional sequential comparison, with separate output directories
bash scripts/whole_body/benchmark.sh 4 8
bash scripts/whole_body/train.sh train --out artifacts/m25/next \
    --lanes 4 --epochs 23 --period 1 --save-every 3 --benchmark --tensorboard \
    --resume artifacts/m25/first/checkpoint.pt
```

- 续训使用**新目录**。epochs 为每个环境本次追加的回合数，4 环境 × 3 回合最多 636 条转移。save-every 为每路完成多少回合后保存一次，提前拒解只终止对应环境。各路达到分段配额后在边界同步，不保存半段物理世界。意外中断从最后一次完整 checkpoint.pt 恢复，未保存部分会重跑。
- 默认 --policy solver。--policy sac 隐藏求解器反馈并关闭相应奖励。--policy rule 使用分阶段参考，不更新网络。--original 关闭可选的 5 N 软代价。--scale 0.2 使用 M2.4 的小幅探索。--level 0 到 2 指定起始等级，--period 默认每 8 回合升一级。种子、任务分布、策略、环境数、批大小和缓冲区容量等配置必须与检查点一致。
- --lanes 4 是本机验证规模，扩容时先用独立输出目录逐档测量。--benchmark 在结束时打印实际采样吞吐和 Hive 整批耗时，包含任务切换开销。同步仿真会等待求解器。避免把一次 RTI 当作实时性保证。
- 只加载自己生成的检查点。检查点保存 actor、双 critic、target、温度、优化器、采样随机流、循环回放和进度。--batch 64，--capacity 100000 为默认值。每个有效批次最多一次更新。

监控与复核命令如下。日志落在每次运行目录的 learner.log、kit.log、metrics.jsonl 中。使用 --tensorboard 后才会写入 tb 目录。只有训练双方成功完成后才应把此次启动视为成功，另查 complete.json 和命令退出状态。

```bash
python3 scripts/whole_body/monitor.py artifacts/m25/next --interval 10
artifacts/m25-linux/venv/bin/tensorboard --logdir artifacts/m25 --port 6007
PYTHONPATH=src:examples artifacts/m25-linux/venv/bin/python \
    examples/whole_body_m25_audit.py artifacts/m25/audit artifacts/m25/first artifacts/m25/next
```

监控的 recent 取当前运行最近 100 个回合，steps、updates 为跨续训累计。审计只核查缓冲区仍保留的转移。若缺少依赖、URDF 校验失败或 IPC 超时，先检查两个进程各自的日志。保持 Git LF 原始模型文件和本地共享目录可写，使用全新目录重试。不要清空系统共享内存。
