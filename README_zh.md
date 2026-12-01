# Unitree RL Lab 实用命令

本机使用 Isaac Lab 2.3.0、Isaac Sim 5.1.0 和 Python 3.11。项目安装和其他机器人说明见 [英文 README](README.md)。

## 加载环境

每次打开新终端，从项目根目录运行命令。

```bash
cd ~/learn/unitree_rl_lab
source ~/miniforge3/etc/profile.d/conda.sh
conda activate /opt/qinggu/unitree_lab/env
```

首次启动 Isaac Sim 时会显示 NVIDIA 许可提示。阅读并同意后输入 `Yes`。

## 训练 Go2

下面的示例启动 32 个并行仿真环境，运行 1 轮 PPO，用于检查训练是否能跑通。开始学习实验时，可以先增加迭代次数，再根据显存余量调整并行环境数。

```bash
python scripts/rsl_rl/train.py --task Unitree-Go2-Velocity --headless \
  --num_envs 32 --max_iterations 1 --seed 42 \
  --experiment_name go2 --run_name smoke
```

| 参数 | 用法 |
| --- | --- |
| `--task` | 选择任务。Go2 速度跟踪使用 `Unitree-Go2-Velocity`。 |
| `--headless` | 关闭图形窗口，适合训练。 |
| `--num_envs` | 同时运行的仿真环境数。数值越大，通常占用越多显存。 |
| `--max_iterations` | 本次运行的 PPO 迭代轮数。每轮包含采样和策略更新。 |
| `--seed` | 指定随机种子，方便在相同设置下对比实验。 |
| `--experiment_name` | 指定实验目录名，例如 `go2`。 |
| `--run_name` | 给某次运行的时间戳目录加后缀，例如 `smoke`。 |
| `--resume` | 从已有 checkpoint 继续训练。用 `--load_run` 选运行目录名，用 `--checkpoint` 选该目录中的模型文件名，例如 `model_100.pt`。 |
| `--video` | 录制训练视频。可用 `--video_length` 和 `--video_interval` 指定片段长度和录制间隔，单位是环境步。 |

示例的 checkpoint 和 TensorBoard 日志会写到 `logs/rsl_rl/go2/<时间戳>_smoke/`。

## 回放测试

以下命令打开仿真窗口，回放 `go2` 实验中最近一次运行的最新 checkpoint。用一个仿真环境观察步态，按 `Ctrl+C` 结束。

```bash
python scripts/rsl_rl/play.py --task Unitree-Go2-Velocity \
  --experiment_name go2 --num_envs 1
```

指定模型时，给回放命令加上 `--checkpoint /实际路径/model_100.pt`。回放脚本也会在 checkpoint 所在目录下的 `exported/` 中导出 `policy.pt` 和 `policy.onnx`。

## 其他常用命令

```bash
./unitree_rl_lab.sh -l                # 查看可用任务
tensorboard --logdir logs/rsl_rl/go2  # 查看奖励和训练曲线
python -m pip check                  # 检查 Python 依赖
```
