# N6.0–N6.1 · 批量动作与机器人模型边界

## 代码归属

| 层次 | 模块 | 可复用范围与下一个拆分点 |
|---|---|---|
| 问题与状态 | action、ddp_problem、manifolds、dynamics、costs | 不引用 Go2。单个问题各节点共享 nx、ndx、nu 和流形，可换动力学与代价。 |
| 数值后端 | backends/torch_ddp、native_step、qp | DDP/FDDP 处理切空间，QP 处理稠密线性不等式。正负单位阵优化依赖装配保证的行布局。 |
| 可抽离算法 | models/go2_riccati、go2_condense、go2_solver_graphs、go2_recovery | Riccati、凝聚与恢复逻辑可复用，现有入口依赖 Go2 的节点数据和图绑定。N6.2 先分离约束行生成与数值装配。 |
| 专用模型 | models/go2_shooting、go2_hybrid、go2_impact、go2_nodes | 37 维状态、36 维切向量、12 个控制、四个点接触。流与冲击作为同一有控制节点进行组合。 |
| 专用任务 | models/go2_multistep、go2_rolling、go2_constraints | 步态、摩擦、速度、落足与恢复逻辑需要按任务实现。 |

通用层不导入机器人模块。用 DDPProblem.from_actions 将每个运行节点的动力学和代价解包成旧后端已有的两个序列。保留原对象，支持已有图缓存和特化实现。action_at(t) 仅用于运行节点。扩展应实现 dynamics 和 cost 协议，单独覆写动作包装器的方法不会改变求解器行为。终端节点仅评估代价，仍需声明与运行模型相同的控制维度。

## 接口约定

- 输入为 x[B,nx]、u[B,nu]。calc 返回下一状态和每环境标量代价。
- calc_diff 返回 (Fx, Fu) 和 (lx, lu, lxx, luu, lxu)。Fx 为 [B,ndx,ndx]，Fu 为 [B,ndx,nu]。非欧氏状态通过 integrate 和 diff 处理。
- 动力学可实现 DynamicsModel，也可用 AutoDiffDynamics 包装可做 torch.func.jvp 的离散 step。step 自行积分，dt 是模型元数据。自动微分按切空间逐列构建参考导数，要求环境之间独立。没有自动导入 URDF 或构造接触约束。

```python
from crocoddyl_batched_mpc import AutoDiffDynamics, BatchedActionModel, BatchedMPC, DDPProblem

def make_solver(manifold, steps, running_costs, terminal, x0, dt):
    actions = tuple(
        BatchedActionModel(AutoDiffDynamics(manifold, 7, dt, step), cost)
        for step, cost in zip(steps, running_costs, strict=True)
    )
    problem = DDPProblem.from_actions(
        actions, terminal, batch_size=len(x0), manifold=manifold,
        device=x0.device, dtype=x0.dtype,
    )
    return BatchedMPC(problem, backend="fddp")
```

## 进入机械臂验证前的检查

[CPU/CUDA 用例](../tests/test_n59_actions.py) 使用 3 环境、6 步、交替 dt、14 维状态和 7 维控制的独立轴积分器。检查解析导数与自动微分、两条 FDDP 控制序列、逐节点重放及非法维度。它只能证明接口可用。

下一步以真实固定基座 7 自由度机械臂替换 step，输入改为关节力矩，先冻结质量矩阵、重力、偏置项、积分与切空间导数，再核对原生单次 FDDP、末端位姿和力矩限制。不要复用 Go2 的接触槽位或其约束行偏移。
