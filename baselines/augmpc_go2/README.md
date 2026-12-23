# Go2 平地随机目标导航基线

[Phase A1 本机记录](A1.md) 已完成 Horizon 单实例 RTI、无 RL 的 MuJoCo 闭环和 MPCHive 多实例测试。完整 IBRIDO、Isaac Sim 4.2、训练收敛及导航成功率仍待验证。Go2 是论文外的移植平台。

## 复现范围

按 [论文 IV、V、VII 节](https://arxiv.org/html/2603.10878v1) 和作者的 [Ubuntu 22 配置](https://github.com/AndrePatri/ibrido-containers/tree/5f48691a0ff77624b07355c2fae230293321f993/ibrido_u22/singularity) 组织三个进程入口。训练使用原版 FakePosTrackingEnv 和 SAC。仿真用 Isaac Sim 4.2 GPU，CPU 集群由 MPCHive 按环境创建进程，通过 EigenIPC 共享状态和控制量。每次启动使用独立命名空间和输出目录。

- Go2Cluster 继承 HybridQuadrupedClusterClient。Go2Rhc 继承 HybridQuadRhc，保留 Horizon 的等式约束多重打靶 ILQR、初始完整求解、平移热启动、部分闭环和单次 RTI。约束处理依赖作者的 horizon ibrido 分支。VertexContact 对法向力和摩擦锥使用截断残差的平方代价，允许违反，须另测裕度。没有添加额外硬力矩约束。
- 31 个状态节点，30 个区间，30 ms 一拍。物理积分 1 ms。每个动作重复 5 拍。6 维基座速度参考和 4 维独立足端请求由策略生成，无预置 Walk 或 Trot。摆动长 20 拍，高 0.1 m，同足禁止重叠。注入节点按论文为 4，公开 Kyon 客户端为 5。原版环境在阈值恰好为 0 时也会请求摆动。
- 原始目标为独立均匀半径 0 至 5 m 和均匀方位角，非面积均匀。速度随距离线性变化，最大 1 m/s。角速度参考和零速采样沿用上游。目标会定期重采样，训练奖励不保证到点停稳。
- 使用仓库自带 URDF，保留惯量、碰撞几何，用碰撞形状显示。四足顺序 FL、FR、RL、RR。初值髋、腿、膝为 0、0.8、−1.6 rad。PD 初值 40 和 1，生成高度 0.36 m。Kyon 无轮模板的每足最小法向力由 50 N 改成 5 N，摩擦系数 0.5。这些 Go2 初值尚未调参。MPC 使用足球中心作为接触参考，几何评分扣除 22 mm 半径。

## 本地复查

在项目根目录、独立 Python 环境中执行。需要 PyYAML、NumPy、PyTorch、mujoco 3.2.7。下载脚本仅获取五份固定版本测试输入。

```bash
D=baselines/augmpc_go2
python "$D/fetch_checks.py"
python "$D/verify.py" --src .cache/src
python "$D/run.py" prepare --src .cache/src --envs 2
```

verify 检查三个作者入口的参数名。用 MuJoCo 计算静态雅可比，在零切向力假设下取最小二范数平衡解。用构造状态检查一次单腿抬落与换目标后的停稳判据。用替代的共享状态调用原版采样和速度换算方法，固定种子 4541，关闭零速掩码。以上均不启动求解器。

本机结果为质量 16.087 kg，前足各 39.27 N，后足各 39.64 N，最大静态关节力矩 5.87 Nm。4096 个目标平均距离 2.4945 m，最大 4.9984 m。单独重置的 2048 个环境在局部更新后全部产生反向平面参考，下一次全量更新恢复。原因是旧版 FakePosTrackingEnv 的局部分支采用当前位置减目标。保留上游源码，正式训练前需在观测写入时核对符号，避免把方法级现象当成策略已收到的观测。

## Linux 原版运行

使用专门的 Ubuntu 22 IBRIDO 工作区。安装 Apptainer，配置作者仓库所需的 GitHub SSH 访问和 NVIDIA NGC 镜像权限。不要复用正在训练的容器目录。作者脚本默认在 HOME/work 下部署，先检查 files/bind_list.sh 中 BASE_FOLDER 及挂载设置。无需私有 Kyon URDF。

```bash
git clone https://github.com/AndrePatri/ibrido-containers.git
cd ibrido-containers
git checkout 5f48691a0ff77624b07355c2fae230293321f993
cd ibrido_u22/singularity
export IBRIDO_CONTAINERS_PREFIX="$PWD"
./setup_container.sh -i -b -stp -ngc "$MY_NGC_KEY"
./run_interactive.sh
```

将本分支项目置于容器可见的 /root/training_data/Crocoddyl-batched-mpc。versions.json 固定七个关键依赖的源码提交，作者的初始化脚本按分支拉取。若版本漂移，在专用工作区对齐版本并重建后再运行。check 只验证提交和模块可发现性。实际动态链接、编译及设备可用性以运行日志为准。

```bash
eval "$(micromamba shell hook --shell bash)"
micromamba activate ibrido
source /isaac-sim/setup_conda_env.sh
source /root/ibrido_ws/setup.bash
cd /root/training_data/Crocoddyl-batched-mpc
D=baselines/augmpc_go2
python "$D/run.py" check
python "$D/run.py" train --envs 2 --steps 32768 --seed 4541
```

两环境只用于检查实例、重置、摆动注入和数据流。小样本可能只覆盖预热。每次运行打印独立目录，查看 run.json、world.log、cluster.log、sac.log。先确认实际完成 RTI、回放池增长和 SAC 更新。论文采用 800 个环境，不能直接按此规模在笔记本上启动。600 万步默认值取自作者的无轮 Kyon 配置。

```bash
python "$D/run.py" eval --checkpoint "$MODEL_FILE" --envs 2 --steps 4096
python "$D/score.py" "$EVAL_DIR/trace.jsonl"
```

MODEL_FILE 为原版保存的策略文件，EVAL_DIR 为评估运行打印的目录。评估单独记录环境 0，每拍取机器人实测基座和关节状态，有额外同步成本。评分可在装有 MuJoCo 的离线环境执行。按目标变化分段，报告距离变化、低基座、各足从 1 cm 内抬至 3 cm 以上再落回的次数，以及连续 17 拍距离不超过 25 cm 且平面速度不超过 0.1 m/s 的停稳事件。这里假设平地世界坐标 z=0 且每次参考更新对应 30 ms，需在真实运行中复核。几何回落不证明承载，需与 PhysX 接触力对齐。短目标、重置、摔倒和完整回合应独立统计，不能把分段结果直接当导航成功率。
