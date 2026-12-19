# L2-F1 · 连续步幅闭环和批量性能

基于 locomotion 3093621。本机 Windows，RTX 4070 Laptop 8 GB，Isaac Lab / PhysX，种子 37。每种规模独立进程单次测量。启用 make_env(..., continuous=True) 或 TensorCrawl(..., continuous=True)，默认保留原离散接口。第一维归一化起步动作 a 对应 20 + 2a mm。首次请求锁定两周期步幅，逐行 reset 清空。plan 表示下方模板及镜像，精确步幅由 stride_mm 保存。相邻整数模板的机身、足端及未来接触位置在设备内线性插值，接触时序不变，随后重新计算 IK、速度和加速度。落足偏差也以连续足端目标为基准。沿用两节点 ContactPreviewGraph，参考通过固定形状输入缓冲区送入完整 MPC CUDA Graph。运动生成与 PhysX 在图外。运行时检查同一图对象持续复用。

闭环用规则指令按目标距离的一半给步幅，左后腿先行，后续速度残差为零，固定两周期。36 至 44 mm 按行循环分配。每个实验运行 109 个 4 Hz 高层步，50 Hz MPC，200 Hz PhysX。每行检查首回合身份、锁定指令、停稳、八次足序和落足恢复、支撑漂移、拒绝和回退。要求各档平均位移严格递增，单行纵向绝对误差最大 0.5 mm，漂移上限 10 mm。相对初态位移与局部终点误差分别记录。单测对照直接按任意小数步幅生成的 1081 节点轨迹，几何容差 1 微米，另含镜像、边界、锁定和独立 reset。

吞吐为全部环境高层转移数除以同步墙钟时间，含状态读取、控制、物理、记录和末步自动 reset，不含策略训练。预热后用后 104 步，含捕获用全部 109 步，均排除 Kit 启动、初始 reset 和离线统计。显存分别记录 PyTorch 峰值已分配、峰值保留，以及第 5、30、60、90、109 步 cudaMemGetInfo 所见设备已用量的最大采样值。设备采样包含其他进程且受 Windows 驱动统计口径影响，不代表进程峰值。每档单次测量，128 档期间同机运行过单元测试。

## 复现

在 isaaclab 环境的仓库根目录执行。

~~~powershell
$i = 'E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH = "$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS = '1'
$out = "artifacts/l2f1_$(Get-Date -Format yyyyMMdd_HHmmss)"
foreach ($n in 128,256,512) {
    python -u examples/check_go2_continuous_stride.py --headless --device cuda:0 --count $n --out $out
    if (!(Test-Path "$out/$n.json")) { throw "missing report $n" }
    if (!(Get-Content "$out/$n.json" -Raw | ConvertFrom-Json).passed) { throw "failed $n" }
}
python -m pytest -s -q tests/test_crawl_tensor.py tests/test_go2_launch.py tests/test_go2_l15d.py tests/test_go2_sac.py
~~~

## 结果

| 环境 | 预热后转移/s | 含捕获转移/s | Torch 分配/保留峰值 MiB | 设备采样 MiB | 半毫米档 MAE mm | 最大漂移 mm |
|---|---:|---:|---:|---:|---:|---:|
| [128](128.json) | 257.2 | 242.4 | 41.8 / 82 | 2500 | 0.1125 | 9.786 |
| [256](256.json) | 384.4 | 367.6 | 64.6 / 122 | 2612 | 0.1104 | 9.803 |
| [512](512.json) | 544.8 | 528.8 | 107.0 / 194 | 2758 | 0.1036 | 9.826 |

896 行均到位停稳，7,168 次落足均满足连续 20 tick 承重恢复，停稳计数至少 55 tick。每档规模均复用同一完整 MPC 图并执行 1,363 批求解，无拒绝或回退。512 行中 18.5、19.5、20.5、21.5 mm 的实测平均位移为 37.087、39.098、41.108、43.121 mm，单行最大误差分别为 0.102、0.112、0.122、0.137 mm。最大漂移距阈值仅余 0.174 mm，后续周期切换须保留漂移检查。此次测量支持本机继续进行控制器验证，未测试带优化器和回放池的 512 环境训练。
