# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

# 阅读路线：启动仿真器 → 加载 checkpoint → 取出策略 → 反复执行观测、推理和仿真。
# 回放中的策略参数保持固定，适合观察机器人运动和测试策略。
"""Launch Isaac Sim Simulator first."""

# 1. 读取回放参数并启动仿真应用。args_cli 是参数对象，通过 args_cli.task 等属性读取。
# --real-time 是开关，argparse 会把参数名中的连字符转换为属性名里的下划线。
import argparse
from importlib.metadata import version

# 'from 包 import 名称' 把包公开的名称导入当前文件。AppLauncher 是 Isaac Lab 提供的通用启动类。
# 这里导入的是 Python API。Go2 的机器人和地形配置稍后由 gym.make 根据任务名加载。
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
# 通过类名调用静态方法，不需要先创建 AppLauncher 实例。
# 方法给同一个 parser 注册 --headless、--enable_cameras 等选项，规定它们的类型和默认值。
AppLauncher.add_app_launcher_args(parser)
# 任务名和并行环境数来自脚本选项，模型选项来自 cli_args，--headless 等来自 AppLauncher。
# 调用 parser 对象的方法。默认读取脚本名之后的命令行参数，按已注册的规则解析，返回 Namespace 对象。
# 例如传入 --num_envs 1 --headless，会得到 args_cli.num_envs == 1（整数）和 args_cli.headless == True。
# 未传 --video 时，args_cli.video 使用默认值 False。参数不合法时，argparse 会打印错误并退出。
args_cli = parser.parse_args()
# always enable cameras to record video
# args_cli.video 是解析 --video 得到的布尔属性。请求录像时，把摄像头开关设为 True，
# 供后面的 AppLauncher 读取。此处的点号用于读取或设置对象上的属性。
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
# 先启动 Isaac Sim，再导入依赖仿真扩展的模块。这与训练入口的启动顺序相同。
# 写成 类名(...) 会创建实例并执行 __init__。这个初始化过程会创建 SimulationApp，启动 Isaac Sim。
app_launcher = AppLauncher(args_cli)
# 读取启动器实例的 app 属性，拿到已经启动的应用。后面用它检查应用状态并在退出时关闭。
simulation_app = app_launcher.app

# 2. 导入回放组件。先启动应用，再导入依赖物理和场景扩展的模块。
"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# 3. 选择任务和模型。输入是 CLI 参数，得到回放用的环境配置、算法配置和 checkpoint 路径。
def main():
    """Play with RSL-RL agent."""
    # 3.1 读取配置。entry_point_key 指向任务注册所用的回放配置；use_fabric= 后的 not 会反转布尔值。
    # 下方的 agent_cfg: 类型 = 值 是带类型提示的赋值，方便编辑器显示这个对象的字段。
    # parse configuration
    # 回放使用任务专门注册的配置。任务仍须与模型匹配，观测顺序和动作维度要对应。
    # --num_envs 1 适合打开窗口观察一只 Go2。没有指定时使用该任务的回放默认值。
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # 3.2 选择 checkpoint。if / elif / else 只走一个分支。
    # 请求发布的预训练模型而找不到时，该分支的 return 会直接结束 main。
    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    # 模型查找顺序为发布的预训练模型、--checkpoint 指定的文件、实验日志中匹配的模型。
    # 回放时 --checkpoint 可直接给路径；续训脚本则用它匹配所选运行目录中的模型文件名。
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # 4. 创建环境并加载策略。gym.make 实例化任务，包装器将观测和动作转换成 RSL-RL 使用的格式。
    # create isaac environment
    # 创建新的仿真环境。模型文件提供网络权重，机器人在新场景里根据当前观测重新生成动作。
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    # 录像从第 0 步开始，输出放在 checkpoint 所在目录的 videos/play 下。
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    # 沿用训练中的向量环境包装器，使默认观测、动作处理与 Runner 的接口一致。
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    # hasattr(对象, '属性名') 检查这个属性是否存在。这里根据配置选择 Runner 类型。
    # log_dir=None 表示回放不为 Runner 创建新的训练日志目录。
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # 先按 agent_cfg 搭好与训练时相匹配的网络，再载入 checkpoint。
    # 这里构建 Runner 是为了复用加载和推理接口，回放流程不调用 learn。
    runner.load(resume_path)

    # obtain the trained policy for inference
    # 取出一个可调用的推理策略。接下来传入当前观测，它就返回这一仿真步要执行的动作。
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # 5. 提取与导出推理网络。try 优先读取新版 runner.alg.policy；出现 AttributeError 时，
    # except 分支改用旧版属性。标准化器和网络一起导出，方便外部调用使用相同输入尺度。
    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    # 如果训练时对观测做了标准化，导出时也要带上对应的变换。
    # 这样外部程序用相同格式输入观测时，网络收到的数据尺度与训练时一致。
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    # checkpoint 用于恢复 Runner 和模型，导出的 TorchScript 与 ONNX 文件供其他程序做推理。
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    # 6. 闭环仿真。输入是一批观测，输出是一批动作；物理推进后再取新观测。
    # 即使 --num_envs 1，观测和动作接口也保留批次概念。
    dt = env.unwrapped.step_dt

    # reset environment
    # 读取包装器初始化后的首批观测。RSL-RL 2.3 版本返回额外信息，因此下面有兼容性解包。
    obs = env.get_observations()
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    timestep = 0
    # simulate environment
    # while 每轮重新判断应用是否还在运行。录完视频时，里面的 break 会跳出整个回放循环。
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        # with 临时进入推理模式，缩进块结束后自动退出。推理不记录用于反向传播的梯度。
        with torch.inference_mode():
            # agent stepping
            # 推理模式关闭梯度记录，节省回放开销。策略从每个环境的观测生成一组动作。
            actions = policy(obs)
            # env stepping
            # 环境应用动作、推进物理，再返回下一次观测、奖励、结束信号和附加信息。
            # 这里只需要下一次观测继续控制，因此用下划线接住另外三个结果。结束环境由任务处理重置。
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        # dt 是每次 env.step 对应的仿真时间。开启 --real-time 时，如果本轮计算较快，
        # 就补足等待时间，让回放速度尽量接近真实时间。
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


# 7. 退出应用。main 内关闭任务环境，随后关闭承载它的 Isaac Sim。
if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
