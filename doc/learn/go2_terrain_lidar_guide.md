# Go2 修改地形与雷达输入（高程图）精简指南

本文档对应任务：`Unitree-Go2-Velocity`  
核心配置文件：[velocity_env_cfg.py](../../source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)

---

## 一、开启并修改训练地形

### 1. 打开复杂地形
在 `velocity_env_cfg.py` 的 `COBBLESTONE_ROAD_CFG`（约第 24–65 行）中，默认只开启了 `flat`，其余地形全部被注释。取消所需地形的注释即可（`proportion` 决定各类地形占比）：

```python
sub_terrains={
    "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
    ),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
    ),
    "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
    ),
    "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        proportion=0.25, step_height_range=(0.05, 0.20), step_width=0.3,
        platform_width=3.0, border_width=1.0, holes=False,
    ),
    "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        proportion=0.25, step_height_range=(0.05, 0.20), step_width=0.3,
        platform_width=3.0, border_width=1.0, holes=False,
    ),
}
```

> **提示**：
> - 刚开始试验可先把楼梯高度上限 `step_height_range` 设温和一些（如 `0.15`~`0.18`），确认收敛后再加难。
> - `CurriculumCfg` 已默认开启 `terrain_levels`，机器狗会自动从简单地形升级到难地形。
> - 回放时如果想同时看到多种地形，可以把文件末尾 `RobotPlayEnvCfg`（约第 413–414 行）中的 `num_cols = 1` 改成 `6` 或 `10`。

---

## 二、修改雷达输入（局部高程图 `height_scanner`）

仓库里已经自带了射线扫描传感器 `height_scanner`（`RayCasterCfg`，约第 96–103 行），它用来模拟激光雷达转换后的**局部地形高程图**。

### 1. 调整扫描范围与分辨率（贴近 Go2 前向雷达）
在 `RobotSceneCfg.height_scanner` 中可以修改扫描框位置与网格密度：

```python
height_scanner = RayCasterCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base",
    offset=RayCasterCfg.OffsetCfg(pos=(0.3, 0.0, 20.0)),  # x=0.3 让扫描区域偏向机身前方
    ray_alignment="yaw",
    pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),  # 17×11=187 维
    debug_vis=False,  # 回放想看扫描点时，可在 RobotPlayEnvCfg 里改为 True
    mesh_prim_paths=["/World/ground"],
)
```

### 2. 把雷达高程图接入观测（两种试验方案）

在 `ObservationsCfg`（约第 215–265 行）中二选一：

* **方案 A：非对称训练（仅给 Critic 看，Actor 盲走 + 历史帧）**
  * 取消 `CriticCfg` 中 `height_scanner` 的注释（约第 256–259 行）。
  * 取消 `PolicyCfg` 中 `self.history_length = 5` 的注释（约第 235 行）。
  * **特点**：训练效果比纯单帧盲走好很多，且**不需要改动真机 C++ 雷达接口**即可直接部署。

* **方案 B：显式雷达输入（直接喂给 Actor 策略，对应实机雷达方案）**
  * 在 `PolicyCfg` 中加入带噪声的 `height_scanner`（模拟真实雷达测距噪声）：
    ```python
    height_scanner = ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        noise=Unoise(n_min=-0.1, n_max=0.1),
        clip=(-1.0, 5.0),
    )
    ```
  * 同时取消 `CriticCfg` 中 `height_scanner` 的注释（Critic 端不加噪声）。

---

## 三、运行与对比试验命令

建议用 `--run_name` 区分每次试验，方便在 TensorBoard 里画对比曲线：

```bash
# 1. 训练（例如：楼梯+雷达方案B）
./unitree_rl_lab.sh -t --task Unitree-Go2-Velocity --run_name stairs_lidar

# 2. 回放并导出 policy.onnx
./unitree_rl_lab.sh -p --task Unitree-Go2-Velocity --load_run <你的运行目录名>
```

---

## 四、后续迁移到 Go2 实机的关键注意点

1. **先做 Sim2Sim 再上真机**：改完地形/观测后，务必先在 `play.py` 和 `unitree_mujoco` 里确认动作平稳，再部署实机。
2. **方案 B 需要补齐 C++ 雷达观测接口**：
   * `deploy/include/isaaclab/envs/mdp/observations/observations.h` 目前只内置了 IMU、关节、速度指令等本体观测，**尚未注册 `height_scanner`**。
   * 实机迁移方案 B 时，需在部署端将 Go2 前置雷达（L1）点云实时投影成局部高程图（与仿真 `GridPatternCfg` 的网格尺寸、分辨率、排列顺序和裁剪范围 `(-1.0, 5.0)` 严格一致），并在 `observations.h` 中新增 `REGISTER_OBSERVATION(height_scanner)` 即可喂给导出的 `policy.onnx`。
