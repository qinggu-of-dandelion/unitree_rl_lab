# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

# 阅读路线：解析参数 → 启动仿真器 → 创建任务环境 → 交给 RSL-RL 训练并保存结果。
# Isaac Sim 计算物理，Isaac Lab 定义机器人如何交互，RSL-RL 负责 PPO 等学习算法。
"""Launch Isaac Sim Simulator first."""


import gymnasium as gym
# 1. 发现任务并读入命令行。注册表提供任务名，argparse 产生 args_cli，Hydra 接收剩下的配置覆盖项。
import pathlib
import sys

# 临时把 scripts/ 放进 Python 的模块搜索路径，以便导入上一级的 list_envs。
# 导入该模块会执行任务注册，然后从 Gymnasium 的注册表中筛出 Unitree 任务名。
sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401

sys.path.pop(0)

tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse

import argcomplete

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# type=int 把输入字符串转换为整数；default=None 表示未提供值。
# action='store_true' 表示写出选项就为 True，例如 --video。choices=tasks 限制任务名。
# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, choices=tasks, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
# argparse 读取已注册的命令行选项；剩下的参数留给 Hydra 覆盖嵌套配置。
# 例如 --num_envs 32 是脚本选项，env.scene.num_envs=32 是 Hydra 配置写法。
args_cli, hydra_args = parser.parse_known_args()

# 2. 启动仿真应用。AppLauncher 读取 --headless 等选项，返回承载任务环境的 simulation_app。
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
# AppLauncher 启动 Isaac Sim 应用，--headless 等启动选项在这里生效。
# 后面的环境模块依赖仿真扩展，所以先创建应用，再导入这些模块。
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 3. 检查版本并加载训练组件。metadata.version 读已安装的包版本，version.parse 按版本规则比较。
"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner  # TODO: Consider printing the experiment name in the terminal.

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

# 这些是 PyTorch 的 GPU 数值计算设置。TF32 可加速支持它的显卡上的部分运算。
# 固定随机种子有助于对照实验，但这些设置并不承诺每次运行都逐位相同。
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


# 4. 组装训练。输入是环境和算法配置，输出是交给 Runner 的批量环境及本次运行目录。
# @decorator 会包装下方的 main。末尾调用 main() 时，包装层读取配置并补齐两个实参。
# 形参冒号后是类型提示，竖线表示可以接受其中任一种类型。
# 这个装饰器根据 --task 找到任务注册的两份配置，并将它们传给 main。
# env_cfg 定义机器人、地形、观测、动作、奖励与重置等。agent_cfg 定义网络和 PPO 的训练参数。
@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    # 命令行显式提供的选项覆盖任务默认值。例如 --num_envs 决定同时模拟多少份 Go2。
    # 同一策略批量控制这些机器人，每一份仿真都为 PPO 提供自己的交互数据。
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    # a if 条件 else b 是条件表达式。命令行有值就用它，否则保留任务默认值。
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    # 统一环境和算法使用的随机种子，方便比较训练设置。分布式训练时再按进程编号偏移。
    # env_cfg.sim.device 供物理仿真使用，agent_cfg.device 供模型计算使用。
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # 4.1 确定运行目录。os.path.join 按平台规则拼接路径，abspath 取得绝对路径。
    # specify directory for logging experiments
    # experiment_name 把相关实验归到同一目录，时间戳和 run_name 标记其中的一次运行。
    # 从旧 checkpoint 恢复时，本次运行仍会使用新目录保存输出。
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # 4.2 创建并包装环境。gym.make 用任务名查找注册的环境类，并把 cfg= 等关键字参数传给它。
    # 同一个 env 对象管理一批并行实例。包装器负责转换接口，也可为环境增加录像功能。
    # create isaac environment
    # gym.make 根据任务名创建环境。以 Go2 为例，观测是策略收到的数值输入，包含目标速度等；
    # 动作是策略发出的控制指令，奖励衡量这一仿真步的表现，结束条件决定何时重置。
    # render_mode 影响画面输出；即使不开窗口，环境仍会计算物理。
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    # env.unwrapped 是剥去外层包装的原始环境。这个分支负责把多智能体任务适配给单智能体算法。
    # 多个并行 Go2 环境相当于同时做多次独立实验；这一分支处理的是同一环境里有多个智能体的任务。
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        # 这三个参数依次指定实验根目录、运行目录匹配规则和模型文件匹配规则，返回旧模型的路径。
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        # **video_kwargs 把字典展开为关键字参数。lambda step: ... 创建一个短函数，
        # 录像包装器每步调用它，按返回的 True 或 False 判断是否开始录制。
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    # 包装器把 Isaac Lab 的批量观测、动作和环境步接口转换成 RSL-RL 使用的格式。
    # 如果配置了 clip_actions，它也会将动作限制在配置的范围内。
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # 4.3 创建 Runner、恢复模型并存档。to_dict() 把配置对象转成字典供 Runner 读取。
    # load 恢复已有 checkpoint，dump_yaml 保存本次实际使用的环境和算法配置。
    # create runner from rsl-rl
    # Runner 负责组织训练。PPO 的 Actor 根据观测给出动作分布，Critic 估计未来累计奖励。
    # checkpoint 保存训练时的模型等状态。继续训练时，下面的 runner.load 负责读取已有 checkpoint。
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    # 把实际使用的配置保存到本次日志中，方便复查和重复实验。
    # export_deploy_cfg 保存部署所需的配置；回放脚本另有策略网络导出的步骤。
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)
    # copy the environment configuration file to the log directory
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    # 5. 执行 PPO。一次迭代先让策略和环境交互、收集数据，再用这些数据更新网络。
    # 继续往下追源码时，可以从 OnPolicyRunner.learn 找到采样循环和算法的 update 调用。
    # run training
    # PPO 的主循环在 learn 内部。每轮先让当前策略与环境交互，收集观测、动作、奖励和结束信号，
    # 再根据这批数据更新网络。PPO 用裁剪后的目标来减弱过大的策略改动带来的收益。
    # max_iterations 指这样的轮数。随机初始化各环境的回合计数可让重置时机错开。
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


# 6. 入口与清理。直接运行文件时 __name__ 等于 '__main__'，因此调用 main。
# 文件顶部的参数解析和启动代码是顶层语句，比这里更早执行。
if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    # 先在 main 中关闭任务环境，再关闭用于承载这些环境的 Isaac Sim 应用。
    simulation_app.close()
