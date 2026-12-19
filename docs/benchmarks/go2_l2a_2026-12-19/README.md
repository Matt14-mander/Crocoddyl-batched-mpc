# L2-A · 单卡 SAC 连续反馈环境

基于 locomotion 1e74965 和 RL_Bezier_MPC 9332362。Windows RTX 4070 Laptop，Isaac Sim 4.5，种子 37。128 行，完整 CUDA Graph 两节点，200 Hz PhysX、50 Hz MPC、4 Hz 高层。每回合最长 36 s。扰动仅在验收子类中启用。

## 训练接口

在 AppLauncher 启动后从 examples/go2_sac_env.py 导入 make_env。env.reset() 返回观测字典和信息。每步调用 env.step(action)，用返回的 policy 观测继续采样。保存 env.transition 中的 obs、action、reward、next_obs、bootstrap 和 identity。自动重置时 next_obs 保存 reset 前末状态，step 返回的新回合观测不可替代它。自然停稳或失败时 bootstrap 为假，时间截断为真。

- 56 维观测依次为本地状态 37 维、目标/44、计划索引/1080、请求数和完成数各除以 8、计划号/9、年龄/1800、拒绝码、上次动作 3 维、当前接触计划 4 维、垂向载荷/150 四维和停稳标志。
- 输入为三维 [-1,1]。起步前第一维选择 18–22 mm 步幅，行走时提供 ±0.5 mm/s 前向参考速度残差。第二维选择左右后腿先行，第三维正值发起步请求。起步后步幅和腿序锁定，承重恢复后自动请求下一足。底层沿用十维指令。尚未开放任意摆动或全向探索。
- 目标随机取 36、38、40、42、44 mm。奖励为纵向绝对误差减少量（米）乘 100，每步减 0.005，到位停稳加 2，失败减 3。到位要求纵向误差不超过 4 mm，横向不超过 10 mm。

## 验收

[实测摘要](summary.json)记录 120 步、1500 批 MPC、15360 条转移。均匀随机动作，首步强制第 0 行起步。127 个自然停稳回合中 86 个到位，41 个未到位。没有执行 SAC 参数更新。正常最大支撑漂移 9.781 mm。

第 8 步 tick 100 将第 0 行第二节点足锚点前移 100 mm，实际触发输入校验拒绝（状态 1）。仅该行终止。保持上一有界力矩 1 tick，下一次可用解接管至高层重置。重置前机身高 0.301 m，漂移 5.875 mm。摘要 fallback_nm 是终止时的末次指令幅值，非拒绝瞬间峰值。先前试验持续零力矩与持续关节保持分别漂移 18.73 和 188.34 mm，均淘汰。本次仅验证瞬时拒绝，未证明持续拒绝或真机安全性。

第 16 步提前触发环境 1 的时间上限。7 次自动重置批次检查同伴缓存。离线检查行号、回合和步号、观测连续性、动作、命令、奖励与终止掩码。在真实副本第 8 步分别滚动身份、动作、命令、奖励、末观测和 bootstrap 一行，六种污染均检出。

本机 artifacts/l2a_final/transitions.pt 的 SHA-256 为 25ca5daf37109e32d384d4a0dd1560e23b45656a088f99692b0b405755401af2。文件按仓库惯例仅本地保存。验收数据含人工故障及截断，训练应使用无注入环境重新采集。

## 复现

在 Isaac Lab 环境设置 INTEGRATION 指向 RL_Bezier_MPC。使用新目录并核对 summary.json，Kit 可能掩盖异常退出。

~~~bash
export PYTHONPATH="$PWD/src:$INTEGRATION/scripts:$INTEGRATION/source/RL_Bezier_MPC:$PYTHONPATH"
out=$(mktemp -d)
python -u examples/check_go2_sac.py --headless --device cuda:0 --out "$out"
test -s "$out/summary.json" && python examples/audit_go2_sac.py "$out/transitions.pt"
python -m pytest -s -q tests/test_go2_sac.py tests/test_go2_l15d.py tests/test_crawl_tensor.py
~~~
