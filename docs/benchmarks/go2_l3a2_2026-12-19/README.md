# L3-A2 · Go2 直行与停稳

Windows，RTX 4070 Laptop，seed 37，200 Hz PhysX，50 Hz ContactPreviewMPC，4 Hz 观测。沿用 [L3-A](../go2_l3a_2026-12-19/README.md) 的规则步幅和物理门槛。仅评估各行首次 reset 前的运动。求解器全程复用同一个完整 CUDA Graph，参考生成和仿真在图外。未训练 SAC。

## 1 m 消融

|方案|改动|耗时 s|巡航 mm/s|4 Hz 速度 MAE mm/s|反向比例|横向峰值 mm|超调 mm|最大支撑段漂移 mm|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|A2-0|原支撑几何|116.75|9.76|33.41|46.90%|27.76|19.37|9.10|
|A2-1|纵向参考混入 60% 单调轨迹|116.75|9.76|15.46|33.62%|27.82|1.04|6.44|
|A2-2|每腿移重和摆动平滑前进四分之一步幅|116.75|9.76|9.46|22.70%|27.91|0|5.58|
|A2-3|压缩时序，提高步幅|59.00|21.08|18.58|21.19%|28.27|0.047|6.86|
|A2-4|恢复期持续前进，横向移重减小|59.00|21.06|16.52|0.42%|24.84|0.090|6.86|

[前三组](baseA2.json) 同批 9 行均通过原门槛。[A2-3](rapid2.json) 改为 14/15/1 拍移重、摆动、落足模板，最后一拍按实际接触延长。三拍确认、连续 20 拍承重后由 50 Hz 调度释放下一足。步幅 40、70、100 mm 起速，按 4.68 s 标称周期生成速度指令，余量 50 mm 内收步。原验收通过，但反向比例仍超标。

[A2-4](flow2.json) 每腿预留 2 mm，在落足等待前 20 拍逐拍推进，支撑几何插值系数从 0.52 降至 0.46。两项联合改动，无法单独归因。反向按 4 Hz 实测纵向速度严格小于零计，超调按 50 Hz 采样。速度仍有明显脉动，不能据此推断匀速行走或自由导航。

## 2 节点验收

|目标 m|仿真秒|落足|巡航 mm/s|反向比例|终点平面误差 mm|停稳拍数|
|---|---:|---:|---:|---:|---:|---:|
|0.50|35.25|28|21.08|1.42%|0.094|59|
|0.75|49.25|40|21.16|0.51%|0.102|52|
|1.00|59.00|48|21.06|0.42%|0.094|58|

[同种子复跑](flow2repeat.json) 指标一致。零拒绝、零回退，周期边界锚点无跳变。每次落足恢复 20 拍，停稳至少 50 拍、末 50 拍纵向跨度 ≤1 mm，平面误差 ≤4 mm，航向误差 ≤2°，漂移 ≤10 mm。提速组额外要求巡航 ≥20 mm/s、总时长 ≤60 s、反向比例 ≤15%、超调 ≤10 mm。单行 passed 记录原门槛，rapid_passed 记录叠加门槛，顶层 passed 汇总。

![A2-4 两节点运动与速度](tracking.png)

## 相同初态和首秒窗口

|节点|纵向速度 MAE mm/s（1 m 行）|三行最大支撑漂移 mm|批求解中位数 / P95 ms|完整试验|
|---|---:|---:|---:|---|
|[2](prefix2.json)|12.88|2.240|7.41 / 7.84|3/3 通过|
|[5](prefix5.json)|12.88|2.239|13.36 / 13.90|[1.25 s 终止](flow5.json)|
|[10](prefix10.json)|11.69|2.523|19.75 / 23.28|[1 s 终止](flow10.json)|

独立首秒实验每批 3 行，CUDA Event 包围输入复制、完整求解图回放和结果复制，剔除前 10 次，取第 10–49 拍（从 0 计），不含 PhysX。首秒只有四次速度观测，10 节点含回退，不能比较巡航。初跑有其他 GPU 进程竞争，不用初跑全程耗时跨组排序。2 节点复跑全程剔除前 10 拍后中位数 7.83 ms、P95 8.48 ms。

5 和 10 节点三行均在首次落足恢复前出现 NO_FEASIBLE_CANDIDATE，分别回退 13 和 9 拍。rejected 是首次拒绝状态码，失败行的 error_mm 为终止位置误差。A2-3 的 [5](rapid5.json) 和 [10](rapid10.json) 节点也失败。未区分 QP 不可行与非线性复核失败，下一步应冻结首拒请求分别诊断。保持 2 节点作为后续对照。初期记录未存 flow 和逐步漂移，摘要中对应字段为空，以本页配置及首秒复测为准。

## 复现

在仓库根目录的 isaaclab 环境执行。每次使用新输出目录。离线报告会对未达标组返回非零退出码，检查 JSON。

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$root="artifacts/l3a2_$(Get-Date -Format yyyyMMdd_HHmmss)"
python examples/check_go2_tracking.py --headless --device cuda:0 --profiles 0 1 2 --out "$root/baseA2"
python examples/report_go2_tracking.py "$root/baseA2"
foreach ($h in 2,5,10) {
    python examples/check_go2_tracking.py --headless --device cuda:0 --rapid --nodes $h --out "$root/rapid$h"
    python examples/report_go2_tracking.py "$root/rapid$h"
    python examples/check_go2_tracking.py --headless --device cuda:0 --flow --nodes $h --out "$root/flow$h"
    python examples/report_go2_tracking.py "$root/flow$h" --plot
    python examples/check_go2_tracking.py --headless --device cuda:0 --flow --nodes $h --first-second --out "$root/prefix$h"
}
~~~
