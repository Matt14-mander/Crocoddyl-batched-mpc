# L2-F2 · 异步步幅重规划

Windows RTX 4070 Laptop，Isaac Lab PhysX，seed 37。一次 512 行混合批次，4 Hz 指令、50 Hz 双节点 ContactPreviewMPC、200 Hz 物理。526 个高层步，6575 次批量求解，同一完整 MPC CUDA Graph，轨迹生成与物理在图外。不同起步时间，完成的行自动 reset 后保持站立。仅记录指定回合。

make_env(continuous=True, cycles=10) 分配十周期容量。每行 reset 后可设置 c.limit（2 至容量）。第一维动作 20+2a mm，起步锁定镜像。后续指令只更新 pending，四次承重恢复后提前提交下一腿请求，回中结束后切换步幅。第二周期模板滚动复用，平移参考及预测落足位置，保留实测锚点和相对落足偏差。动态模式关闭逐步速度残差。原两周期接口不变。

## 实测

|组|行数|步幅 mm|平均位移 mm|最大终点误差 mm|最大单段漂移 mm|最大分足累计 mm|
|---|---:|---|---:|---:|---:|---:|
|A|86|20 × 4|80.103|0.120|9.718|42.982|
|B|86|18 至 22 递增|100.130|0.147|9.779|52.371|
|C|85|22 至 18 递减|100.082|0.097|9.765|52.626|
|D|85|18、22 交替两次|80.127|0.142|9.746|43.008|
|E|85|独立均匀随机六周期|120.270|0.138|9.755|62.366|
|F|85|20 × 5，21.6 × 5|208.125|0.137|9.710|100.434|

[分组数据](summary.json) 中各足顺序为 FL、FR、RL、RR。累计量为每足各支撑段相对段起点的三维位移峰值之和，包含可恢复形变，不能直接解释为净滑移。只对单段施加 10 mm 上限，累计量作诊断。终点按局部 x 误差 0.5 mm、横向 10 mm 验收，位移相对初态。E 的目标为每行随机步幅之和。F 在第 240 高层步（第五周期内）从 200 改至 208 mm，按剩余计划距离均分，未使用实测位置反馈调整步幅。此次为规则测试，未训练策略。

第 8 步在 RL 摆动中重置第 0 行，逐项比较其余 511 行的调度缓存、回合身份、指令、接触掩码、热启动、接触力、待发力矩。重置行重新起步。逐 tick 检查周期切换，核对各周期实际生效步幅。边界及随后两拍锚点跳变为零，发往执行器的关节力矩相邻拍最大变化 0.190 Nm 以内（门限 0.3 Nm）。全部 512 行停稳至少 51 拍，11596 次落足各恢复承重 20 拍，无拒绝或回退。

## 复现

在 isaaclab 环境仓库根目录运行，使用新的输出目录。仿真退出后用独立审计脚本检查结果。

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$out="artifacts/l2f2_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -u examples/check_go2_dynamic_stride.py --headless --device cuda:0 --out $out
python examples/report_go2_dynamic_stride.py $out
if ($LASTEXITCODE) { throw "L2-F2 failed" }
python -m pytest -s -q tests/test_crawl_tensor.py tests/test_go2_launch.py tests/test_go2_l15d.py tests/test_go2_sac.py
~~~
