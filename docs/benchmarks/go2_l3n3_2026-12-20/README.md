# Go2 L3-N3 五节点混合后端、自由选足与在线 SAC

## A～C 冻结和扩容

冻结 locomotion 的 [edfb2c5](../go2_l3n2_2026-12-20/README.md) 五节点控制顺序、权重和门槛。先原局部 QP，再 A4-2 高度修正，再用冻结非线性 fe3f65a 的一次和四次 SQP 预算。保持 5 ms 物理、20 ms MPC、250 ms 策略。复用 [B2](../go2_l3b2_2026-12-20/README.md) 受保护的原地摆动，67 维观测和十维归一化动作。前六维是小幅机身速度残差，后四维选择发起时间与单条摆动腿。没有开放前移落脚点、多足同时离地或到位停稳。米级规则 crawl 的结果不适用于此动作解码器。

本机 RTX 4070 Laptop 8 GiB，Isaac Sim 4.5，RL_Bezier_MPC 9332362，种子 37。每档 32 步，400 批 MPC。第 5 步单独重置第 0 行并核对邻行缓冲。沿用 B2 原检查，包含动作与指令、事件来源、终止和截断、观测相邻性、奖励与经验逐项回读。三足承重抬高至少 10 mm，落足高度误差不超过 5 mm，连续 3 拍确认，连续 20 拍恢复，支撑漂移上限 10 mm。

|环境|有效转移/s|MPC 批中位/P95 ms|Torch 峰值分配/预留 MiB|漂移 mm|
|---:|---:|---:|---:|---:|
|8|12.38|18.37 / 20.26|23 / 74|5.12|
|32|45.40|25.02 / 26.22|43 / 96|5.12|
|128|107.37|57.28 / 63.21|122 / 186|5.14|
|256|139.04|106.29 / 108.94|225 / 344|5.16|
|512|164.40|209.74 / 212.64|434 / 626|5.16|

b*.json 均为 --sparse 采集，全部原局部 QP 接受，零失败与回退。吞吐从第 6 步起计算，含仿真与写池。求解耗时按整批同步计时，剔除首次捕获。显存不含 Isaac 非 Torch 分配。不同规模各一次，未验证实时性。

## D 调度对照

实测窗口未触发重试，因此另将 A3 的正常及首拒快照复制并按非连续行混排为 128 行，独立于 PhysX 采样。分别插入 0、1、17、32 行首拒。每个场景交替计时 11 次，含首轮 QP 与修正，见 w*.json。全部选路一致，未拒绝行输出逐元素一致。仅覆盖局部及高度修正路径，不推断 SQP 性能。

- w16、w32、w64 按行压缩，尾批重复首行并只写回真实行。单行拒绝时 w16 将中位耗时从 114.11 降到 76.53 ms。但改变批量布局后首步力矩差最大约 3.52e-5 N·m，三种批宽均未通过 atol=rtol=1e-7 的输出对照。保留实验入口，未调整物理门槛。
- w0 是默认 FastHybrid，原批宽按需重试，仅全批可用时直接复用图输出。四种情况与 N2 的选路和六组数值输出完全一致。无拒绝时 58.71 → 56.91 ms，有拒绝时未观察到稳定提速。

默认路径复测 fast512.json 全部通过，204800 行次零拒绝，获准、开摆、恢复和最大漂移均与 b512 一致。批中位 209.62 ms，P95 225.06 ms，154.35 转移/s。两次运行不能证明端到端提速。

## E～F 真实转移和 SAC

train.json 采用 --sparse，但 1,280,000 行次都使用首轮 QP。512 环境各 200 步，50 s 仿真。16 步均匀随机预热，随后逐步用当时 actor 随机采样，写池后均匀抽取 256 条做一次 SAC 更新。保留真实请求动作，另核验执行命令和跨步落足归属。若出现失败或回退则排除该转移且整轮判失败，不能将该筛选策略直接用于学习失败惩罚。该轮没有筛掉任何转移。

- 102,400 条唯一转移，184 次更新，812.81 s，125.98 条/s，含图启动、仿真、核验和梯度更新。Torch 峰值分配 436.44 MiB，预留 704 MiB。
- 11,264 次获准，11,263 次实际开始摆动，11,156 次完成承重恢复。窗口末尚未恢复的 108 次未计为成功。最大漂移 6.25 mm，无拒绝、失败或超时。
- Actor 参数变化 L2 范数 0.997，首次与末次双 Q 损失 4.973 和 0.024。均值策略重载核对通过。独立回读经验，按前缀重放策略采样、全部更新、损失和最终模型参数通过。原始 checkpoint 和经验池保留在本机 artifacts/n3，见 hashes.txt。
- 到位计数 0，均速模长含移重摆动，不能当作净前进速度。没有完整目标到达评估，也未证明策略优于随机选足。下一步应加入可控的水平落脚点，再用相同初态和目标比较关闭采样后的净位移、速度跟踪和停稳。

## 复现

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
New-Item -ItemType Directory -Force artifacts/n3 | Out-Null
foreach ($n in 8,32,128,256,512) {
    python -u examples/train_go2_n3.py --headless --device cuda:0 --sparse --count $n --out artifacts/n3/b$n.json
}
python -u examples/train_go2_n3.py --headless --device cuda:0 --count 512 --out artifacts/n3/fast512.json
python -u examples/train_go2_n3.py --headless --device cuda:0 --sparse --count 512 --train --steps 200 --out artifacts/n3/train.json
python examples/audit_go2_n3.py artifacts/n3/train.json
foreach ($width in 0,16,32,64) {
    python examples/bench_go2_n3.py --width $width --out artifacts/n3/w$width.json
}
python -m pytest -s -q tests/test_go2_n3.py tests/test_go2_n2.py tests/test_sac.py tests/test_free_contact.py tests/test_preview_graph.py
~~~

Isaac 退出码不保证成功，请核对本次生成的 JSON 及 passed。非零批宽的调度对照在数值不一致时保存报告后返回非零。重放审计针对本次无终止、无截断的固定窗口，使用同一 GPU 环境。
