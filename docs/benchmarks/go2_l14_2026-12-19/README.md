# L1.4 · Go2 行走状态机与运动参考张量化

基线 f379542，Isaac Lab 集成仓库 9332362，Windows 11、RTX 4070 Laptop 8 GB、Torch 2.7.0+cu128、Isaac Sim 4.5。短测从 12 月 18 日晚持续到 19 日凌晨，种子 37。保留 L1.3 五节点、50 Hz ContactPreviewMPC 和 200 Hz 物理仿真。4 Hz 高层输入是脚本生成的十维动作，启用前进和逐足请求。未训练 SAC。

## 结果

[八环境两周期验收](tensor_8_full.json)沿用 [L1.3 的检查](../go2_l13_2026-12-18/README.md)。1463 批、11704 行 MPC 均可用。8 个不同起摆时刻，1200 个混合接触 tick，516 个切换窗口。第 100 tick 重置第 0 行，其余行缓存未变化。64 次落足均通过 10 mm 净抬高、10–30 mm 落足位移、连续 3 tick 四足确认和 20 tick 承重恢复检查。8 行全部连续停稳 50 tick，最大纵向误差 0.159 mm，最大支撑漂移 9.724 mm，距离 10 mm 上限只剩 0.276 mm。32 和 128 行只测短窗口。

| 环境 | 版本 | 批均值 ms | 批 P95 ms | 转移/s | allocated MiB | reserved MiB | 批外估算 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | [legacy](legacy_8.json) | 190.29 | 262.73 | 2.47 | 53.06 | 72.00 | 69.95 |
| 8 | [tensor](tensor_8.json) | 206.72 | 269.92 | 2.41 | 18.08 | 32.00 | 59.11 |
| 32 | [legacy](legacy_32.json) | 213.49 | 293.79 | 7.93 | 64.11 | 82.00 | 110.19 |
| 32 | [tensor](tensor_32.json) | 210.08 | 374.60 | 9.52 | 40.18 | 50.00 | 59.62 |
| 128 | [legacy](legacy_128.json) | 205.51 | 280.30 | 24.49 | 193.82 | 308.00 | 213.74 |
| 128 | [tensor](tensor_128.json) | 479.62 | 545.13 | 17.01 | 128.99 | 156.00 | 124.04 |
| 128 复测 | [legacy](legacy_128_repeat.json) | 455.97 | 496.09 | 10.97 | 193.82 | 308.00 | 480.13 |
| 128 复测 | [tensor](tensor_128_repeat.json) | 466.08 | 502.05 | 17.60 | 128.99 | 156.00 | 117.23 |

同规模两版的接触窗口、落足数与计时步数相符。峰值分配分别降低 65.9%、37.3%、33.4%。8 行吞吐降低 2.1%，32 行提高 20.0%。128 行首轮降低 30.5%，交换运行顺序复测则提高 60.5%。首轮张量版计时观察到其他 Python GPU 进程，未独占设备；同一旧版的两轮求解均值也从 205.51 增至 455.97 ms。两轮求解外估算时间都下降，但没有证据支持固定的整体加速比。后续应在独占机器上交替重复测量。长测 29.25 s 仿真耗时 851.42 s，仅用于物理验收。

## 应用侧改动

- 将逐行 Python 时钟替换为 TensorCrawl 的设备端缓冲，批量推进转移、抬脚、落足确认、预压、恢复、回中与停稳。重置按布尔行掩码处理，不重置公共物理时钟。
- 在设备端一次生成 18–22 mm、间隔 1 mm 的两种镜像顺序共 10 份模板。三次 CoM 校正按模板和落足序号并行。步幅限制与自动验收用例匹配，其他步幅会标记失败。接触后三维漂移原点和 XY 参考按实测落足更新，修正量在同一只脚下一次摆动期间平滑衰减。
- 每次只对五节点预测窗口和差分需要的邻近样本计算解析 IK。沿用 URDF 几何与负膝角分支，适用于水平机身、平地直行，超出几何可达域或关节界限会标记失败。旧路径按落足事件逐行迭代修正剩余轨迹。
- 新路径在控制 tick 内不再逐行把状态、载荷和足端位置送回 CPU。失败行锁存并置零力矩，在下一高层边界检查。高层日志、reset 审计、仿真器内部调用和求解器仍可能同步。整段求解的 CUDA Graph 试验在接触系统线性求解处捕获失败，未启用。

## 测量口径

每个模式和规模各启动一次独立 Isaac 进程，先旧版后三档张量版，无策略更新。短测总计 20 次高层决策，前 5 次预热，后 15 次计时，共 187 次 MPC 批调用。每 8 行重复 L1.3 脚本，只在第 100 tick 重置第 0 行。短测结束时该行已触地但未完成承重恢复，完整恢复与停稳单独用 8 环境长测验证。规模对照均移除 L1.3 的快照落盘与采集。有效转移按通过有限值、终止和 MPC 可用性检查的 step 返回值累计，手动 reset 位于两次 step 之间，不计作新样本。

- 求解时间用同一 CUDA 流上的事件包围 compute，统计整批，包含该区间内 GPU 等待主机派发的时间。
- 吞吐按全部行的高层转移数除以同步墙钟，含动作、传感器、参考、MPC、物理仿真、reset 和检查。用每批墙钟减去平均事件时间估算其他开销，不能视为独立 CPU 计时。
- 显存为预热结束后 PyTorch 的峰值 allocated 和 reserved，含仍在使用的模板等常驻张量，不含 Kit、PhysX 等外部分配。8 和 32 行各单次短测，128 行两次短测，系统负载、温度及缓存均可能影响差异。

## 复现

在 Isaac Lab 环境，从本仓库根目录执行。INTEGRATION 指向 RL_Bezier_MPC 根目录。使用新目录并检查报告，Kit 可能掩盖 Python 错误退出码。

~~~bash
set -e
export PYTHONPATH="$PWD/src:$INTEGRATION/scripts:$INTEGRATION/source/RL_Bezier_MPC:${PYTHONPATH:-}"
OUT=$(mktemp -d)
echo "$OUT"
for mode in legacy tensor; do
  for n in 8 32 128; do
    python -u examples/check_go2_l14.py --headless --device cuda:0 --integration "$INTEGRATION" --mode "$mode" --envs "$n" --output "$OUT/${mode}_$n.json"
    test -s "$OUT/${mode}_$n.json"
  done
done
python -u examples/check_go2_l14.py --headless --device cuda:0 --integration "$INTEGRATION" --mode tensor --envs 8 --full --output "$OUT/tensor_8_full.json"
for mode in tensor legacy; do
  python -u examples/check_go2_l14.py --headless --device cuda:0 --integration "$INTEGRATION" --mode "$mode" --envs 128 --output "$OUT/${mode}_128_repeat.json"
done
python examples/audit_go2_l14.py "$OUT"
python -m pytest -q tests/test_crawl_tensor.py tests/test_contact_preview.py tests/test_go2_l13.py tests/test_locomotion.py
~~~
