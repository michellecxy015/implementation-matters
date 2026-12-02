训练入口：python train_corrected_v2.py

仅 Corrected TRPO+，Walker2d-v2 / Hopper-v2 / Humanoid-v2 各 40 runs，种子 0--39。
每 run 为 488 次更新，每次 2048 训练环境步。保留各 preset 的其他超参数及诊断开关。
沿用已有可运行 Gym v2 的 Python 环境；不安装依赖，不使用 Docker，不映射为 v4。
请完整保留包内目录结构；单独的训练入口依赖同包中的 reproduce.py 和 src/。

先查看计划（不训练）：python train_corrected_v2.py --dry-run
可选短跑：python train_corrected_v2.py --runs 1 --updates 2
正式训练：python train_corrected_v2.py

结果保存在 results/corrected-v2-时间-编号/，每次运行生成新目录，不覆盖旧数据。
batch_status.json 记录任务状态；每个 run 的目录包含模型、训练日志、配置、版本及 KL 上限轨迹。
本脚本不支持断点续训。停止后再次运行会创建新批次。单个 run 失败后记录错误并继续后续 runs。
任务 ID 的 v2 与 MuJoCo 引擎版本是两项设置：沿用已有引擎，实际版本写入 batch_status.json。
与之前 Released 对照时，需保持引擎、依赖、种子及其他训练设置一致。
