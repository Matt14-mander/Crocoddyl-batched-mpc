# N4.2–N4.4 Go2 触地速度重置与冲量约束

**结论**　对上一轮相同的 162 组工况重跑，单独接入速度重置使摆动净空合格数从 108 增至 162，冲量可行事件仍为 0/648。显式约束冲量和落点后，10 节点、8 次 SQP 预算下 Trot 有 27/27 组通过全部离散物理检查，Walk 为 6/27。通过检查的 33 组中，只有 3 组同时满足末次力矩修正量阈值。

## N4.2 原生冻结

在 Linux 使用 Crocoddyl 3.2.1、Pinocchio 4.0.0 和 NumPy 1.26.4。ActionModelImpulseFwdDynamics 采用世界对齐的三维点冲量，恢复系数与逆阻尼均为零，开启冲量导数。单足、两组对角双足、两组三足、四足共 6 种支撑集合，分别加载 0、1.5、3 kg 机身原点集中质量。使用确定性扰动姿态和非零入射速度。这些是映射测试，包含不满足单边接触的输入。

两次独立生成的 [impact.npz](impact.npz) 哈希完全一致。[manifest.json](manifest.json) 记录生成器（LF 行尾）、URDF 与数据哈希。原生解析导数与步长 1e-6 的流形中心方向差分最大绝对差为状态 1.65e-9、冲量 4.88e-11。

## N4.3 冲击映射与导数

KKT 的第一行是 M Δv − Jᵀ Λ = 0，第二行是 J Δv = −J v⁻。采用固定四足槽位，未激活的冲量为零。更新 q⁺ = q⁻、v⁺ = v⁻ + Δv。通过 K dy = db − dK y 对 36 个状态切空间方向隐式求导，复用名义 LU 分解。

[CPU 和 RTX 4070 Laptop 对齐记录](impact_compare.json)使用 Torch 2.7.0+cu128 和 float64。CUDA 对原生的最大绝对差如下。

| 量 | 最大绝对差 |
|---|---:|
| 冲击后状态 | 4.02e-15 |
| 世界系冲量 | 1.94e-16 N·s |
| 状态完整 Jacobian | 1.42e-13 |
| 冲量完整 Jacobian | 6.96e-15 |

CUDA 的速度约束与动量平衡残差均小于 6e-16。另用独立方向差分验证冲击映射以及连续动力学与冲击复合后的状态、冲量对 x 和 u 的导数。原生对齐范围限于冲击映射，整段混合求解器没有做跨后端逐迭代等价证明。

## N4.4 混合递推

在接触增加前一个控制区间的末端组合 Euler 流映射 f 和冲击映射 R。FDDP 及 SQP 使用 Rₓ fₓ、Rₓ fᵤ 传播状态扰动，连续支撑力保留冲击前的导数。仅释放脚时保持原速度。每次落足检查重新从上一个节点和已优化控制量计算触地前速度，独立求解冲量并对照已存储的触地后速度。主扫描最大重放差为 1.34e-15 以内。投影采用预设无滑移模式，即使冲量不合格也继续计算供离线分析。禁止将未通过检查的轨迹作为可执行控制指令。

[上一轮基准](../go2_n32_n41_2026-12-19/README.md)的参考、初值、权重、20 ms 步长和载荷均保持一致。每个时域 54 组，Walk 与 Trot 各 27 组。主扫描保持一次原生风格 FDDP 与最多四次 SQP。落足事件计数以接触模式切换为单位，对角双脚同时落地计一次。

| CUDA 仅重置 | 净空通过，前 → 后 | 落点通过，前 → 后 | 冲量通过，后 |
|---|---:|---:|---:|
| 10 节点 | 54 → 54 | 13 → 48 | 0/108 |
| 20 节点 | 27 → 54 | 29 → 99 | 0/216 |
| 30 节点 | 27 → 54 | 45 → 153 | 0/324 |

主扫描全部轨迹满足支撑力与力矩约束，全部新接触脚接近方向合格。648 次落足中只有 417 次所有法向冲量非负（容差 1e-7 N·s），没有事件通过圆形冲量锥。所有 300 次落点合格事件都属于 Walk。无滑移运动学投影不能保证物理可实现。

## 补充消融

在 WSL Torch 2.2.2 CPU 做 10 节点配对。冲量组将冲量导数加入凝聚 QP，用 |Λx|+|Λy| ≤ μ Λz 约束所有碰撞后支撑脚。各面除以 dt 后收紧 1e-6。联合组另加世界系逐轴 ±1.1 mm 落点盒，线性化约束用 1.099 mm，包含保留支撑脚。真实重新积分后复查。恢复阶段按最大违反量选步，混合使用力、力矩、冲量除以 dt 和毫米位置误差，未做无量纲归一化。

| 10 节点方案 | Walk 冲量通过 /54 | Trot 冲量通过 /54 | Walk 全通过 /27 | Trot 全通过 /27 | settled /54 |
|---|---:|---:|---:|---:|---:|
| 重置，4 次 | 0 | 0 | 0 | 0 | 54 |
| 加冲量，4 次 | 4 | 51 | 0 | 0 | 9 |
| 加冲量，8 次 | 35 | 54 | 2 | 0 | 12 |
| 联合，4 次 | 3 | 54 | 0 | 18 | 0 |
| 联合，8 次 | 34 | 54 | 6 | 27 | 3 |

全通过要求优化中施加的约束满足容差，摆动内部节点无穿地、中点 ≥ 5 mm，并且每次落足均通过 2 mm 锚点、接近方向、冲量锥、动能及接触速度检查。settled 要求求解中显式约束可行、最后 QP 收敛且末次建议力矩变化 ≤ 0.001 N·m。不同方案的求解约束集合不同。全通过不代表收敛或闭环稳定。CPU 与 CUDA 联合 8 次的各案例可行、收敛及落足通过数一致。Walk 的 21 组失败中，9 组连连续支撑力或力矩检查也未通过。优化预算耗尽不能证明问题无解。

仅在 μ=0.6、支撑力下限 1 N 的三档载荷上，另做 CPU 联合 8 次复核。20 节点通过 5/6，未通过者为空载 Walk，4 次落足仅 2 次通过。30 节点通过 6/6。12 组均未达到 settled。没有对长时域联合约束做完整参数扫描。仍需检验连续时间净空、模式选择、滑移和真实闭环。

## 复现

从独立工作树根目录运行，确保 src 在 PYTHONPATH。原生生成命令使用原生环境，其他命令使用对应 Torch 环境。汇总目录只存放本次实验文件。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts/n44
python -m examples.go2_impact_native artifacts/new_impact
python -m examples.go2_impact_compare artifacts/n44/impact_compare.json cpu cuda
python -m examples.go2_multistep_sweep cuda artifacts/n44 10 20 30 --hybrid
python -m examples.go2_multistep_sweep cuda artifacts/n44 10 --anchors --eight
python -m examples.go2_multistep_sweep cpu artifacts/n44 10 --hybrid
for mode in --cone --anchors; do
  python -m examples.go2_multistep_sweep cpu artifacts/n44 10 "$mode"
  python -m examples.go2_multistep_sweep cpu artifacts/n44 10 "$mode" --eight
done
python - <<'PY'
from examples.go2_multistep_sweep import run
from pathlib import Path
import json
grid = [(g, .6, 1., w) for g in ("walk", "trot") for w in (0., 1.5, 3.)]
for T in (20, 30):
    rows = run(T, "cpu", grid, hybrid=True, constrain_impulses=True, anchors=True, iterations=8)
    Path(f"artifacts/n44/nominal_{T}.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
PY
python -m examples.go2_hybrid_summary artifacts/n44
python -m pytest -q tests/test_go2_impact.py
```

[分组统计](summary.csv)逐组校验上一轮工况标识。Windows 冲击测试 5 项通过，WSL 相关回归 24 项通过、4 项 CUDA 测试排除。
