# L3-N4 速度条件水平落脚与在线 SAC

本机 RTX 4070 Laptop，Isaac Sim 4.5，seed 37。沿用 N3 五节点混合 MPC，50 Hz 控制、4 Hz 策略。冻结非线性对象 fe3f65a 仅通过 git archive 读取。

## A～C 运动接口

复用 rapid/flow 轨迹、负膝 IK、实测落足对齐与 20 拍恢复。根据目标距离生成速度，以 4.68 s 换算周期位移，规则起步 40 mm，后续每周期递增上限 30 mm，最大 100 mm。前向动作叠加 ±8 mm，剩余不超过 50 mm 时关闭步幅残差，按实测余距收步，步幅限制 20～100 mm。四足各推进一次，横向移重随支撑三角形变化，非侧向走。换足序时按新摆动节点重算上一落足修正衰减时间，持续支撑锚点保留。

65 维观测，十维动作。前六维沿用 N3 速度残差幅度，后四维在周期入口排序，负值优先。每周期锁定一次顺序，单足离地，时长与恢复由控制器调度。与 N3 不同，不能任意暂停或重复同一足。--unrestricted 开放全部 24 个排列，8 行实验 4 次失败、16 行次拒绝、最大漂移 56.54 mm。默认按四足分数选 RL→FL→RR→FR 或其左右镜像。保护组不能代表全部排列通过。

## D～E 随机探索

每档 32 步、8 s，第 5 步中断第 0 行并检查邻行。全部保护组最终零拒绝、零失败。吞吐按去掉前 6 步的墙钟时间计算，部分测试与回归共享 GPU，非独占基准。Torch 峰值不含整个 Isaac。落足数为各行最大完成计数之和。文件 g*.json 为保护组，b8.json 为全排列，rule.json 和 b8.json 采集于增加 guard 标记前。规则分数在两种解码下选同一序列。

|环境|转移/s|Torch MiB|最大漂移 mm|恢复落足|
|---:|---:|---:|---:|---:|
|8|11.72|42|6.01|47|
|32|43.48|63|6.30|191|
|128|97.83|152|6.40|767|
|256|93.16|265|6.56|1535|
|512|132.30|495|6.55|3071|

## F 在线训练与首回合复评

两级 QP 均保持原批宽。初始 32 环境长训练在非线性首次捕获 solve_ex 时发生 CUDA capture 错误。仅将两级 QP 拒绝后的非线性候选按 8 行分批，尾批填充不写回，保留原独立物理复核。修正后完成相同设置，未证明不同批宽逐位一致。前面五档保护组均未调用非线性，三行复评走原路径。

32 环境 240 步共 7680 条，前 8 步随机，随后每步均匀采样 256 条更新一次，共 232 次，含失败终止样本。218.38 s，96000 个 MPC 行次均可用，其中 2407 次高度修正、1 次四步 SQP。20 次物理失败、2 次超时，最大漂移 10.027 mm，训练窗口未通过。未逐项定位全部失败原因。short 是 32×60 步预实验，evalshort 是其均值策略。extended 是独立 8×240 步训练。fixed 是修正后主训练，trained 是其重载后均值策略。

[comparison.json](comparison.json) 按首回合对照，忽略自动重置后的运动。各文件顶层 routes、mean_dx 等为整个仿真批次统计，含已结束行的后续步，不能作为终点。速度误差为 4 Hz 前向速度 MAE，失败回合仅统计到中止。arrived_stable 单独描述到位停稳，original_gate 完整保留原固定足序、规则步幅、加减速、巡航、回摆、超调和停稳门槛。

|策略|到位停稳|原门槛|0.5 / 0.75 / 1 m 终点误差 mm|速度 MAE mm/s|
|---|---|---|---|---|
|规则|3/3|3/3|0.066 / 0.082 / 0.066|13.88 / 14.64 / 16.49|
|随机|2/3|0/3|0.064 / 0.166 / 632.691|14.23 / 14.54 / 17.28|
|SAC|3/3|0/3|0.060 / 0.085 / 0.062|14.00 / 14.95 / 16.72|

随机 1 m 在 0.368 m 提前失败。SAC 三组首周期均 RR 起步，后续 RL 起步，步幅偏离规则。旧报告只把 ≥99.99 mm 的周期当作巡航，SAC 未进入该档，cruise_mps=0 表示无对应样本。三组耗时均与规则相同。结果支持保护动作与 MPC 联动，未证明 SAC 优于规则或独立学会制动。下一步应记录逐项失败原因并增加多种子和未训练均值策略对照。

## 复现

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
New-Item -ItemType Directory -Force artifacts/n4 | Out-Null
function Invoke-Go2N4Trial($name,$mode,$count,$steps,$options) {
    python -u examples/train_go2_n4.py --headless --device cuda:0 --mode $mode --count $count --steps $steps --out "artifacts/n4/$name.json" @options
}
Invoke-Go2N4Trial b8 probe 8 32 @('--unrestricted')
foreach ($n in 8,32,128,256,512) { Invoke-Go2N4Trial "g$n" probe $n 32 @() }
Invoke-Go2N4Trial rule rule 3 240 @()
Invoke-Go2N4Trial random random 3 240 @()
Invoke-Go2N4Trial fixed train 32 240 @()
Invoke-Go2N4Trial trained trained 3 240 @('--checkpoint','artifacts/n4/fixed.pt')
python examples/report_go2_n4.py artifacts/n4
~~~

检查新生成的 JSON 和 passed，不能仅依据 Isaac 退出码。模型、经验池和首回合轨迹留在本机 artifacts/n4。
