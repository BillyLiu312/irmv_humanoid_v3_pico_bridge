# irmv_humanoid_v3 独立部署

两个仓库分别保存训练控制器和在线桥接。目标运行机器只需本桥接仓库及配套 Release；PartyMimic 仓库用于维护训练、重定向、导出和机器人资产来源。

| 内容 | 位置 |
| --- | --- |
| 训练与控制器源码 | https://github.com/BillyLiu312/irmv_humanoid_v3_partymimic |
| Pico、IK、缓冲、ONNX 推理、MuJoCo 后端 | https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge |
| 冻结运行资源 | 本仓库 Release `irmv_humanoid_v3_description_20261210` |

## 新机器安装

需要 Linux、Git、Python 3.10 至 3.12、uv。仓库及 Release 可从 GitHub 获取；使用 gh 下载时按本机配置登录。

```bash
gh auth login
gh auth setup-git
gh repo clone BillyLiu312/irmv_humanoid_v3_pico_bridge
cd irmv_humanoid_v3_pico_bridge
bash scripts/setup.sh
uv run --frozen python scripts/validate.py
bash scripts/demo.sh replay
```

`setup.sh` 固定上游 sim2real/GMR 提交并应用补丁，安装锁定 Python 依赖，缺少原训练目录时自动下载部署包。解包前校验 `configs/project.json` 中的 SHA256，随后核对包内逐文件哈希。`artifacts/` 不进入 Git，默认回放从 `artifacts/motions/` 读取。

也可先通过浏览器下载对应版本 Release 的 `irmv_humanoid_v3_description_20261210_deploy.tar.gz`，离线复制到目标机器后安装：

```bash
python3 scripts/irmv_humanoid_v3_artifacts.py install /path/to/irmv_humanoid_v3_description_20261210_deploy.tar.gz
bash scripts/setup.sh
```

部署包包含 ONNX、配套 YAML、数值样例、SDK manifest、冻结机器人 URDF/MJCF、网格、参数、场景和一条默认行走回放。仅下载 ONNX 不足以运行本桥接。其他回放数据可通过 `--motion /path/to/clip.npz` 指定。实时 Pico 模式不需要训练动作库。

## 接入真实 Pico 与机器人

Pico PC Service、Python binding、全身标定和跨机器连接见 [主运行说明](README.zh-CN.md)。先运行 `calibrate-pico`，再运行 `publish --source pico`。本包的 `sim` 命令始终连接 MuJoCo。

当前没有 IRMV 真机后端。实现 `RobotIO.read_state()` 和 `RobotIO.write_command(q_target, dq_target, tau_ff, kp, kd)` 后，才能把 `TrackingPolicy` 接到真实电机；不能直接把 MuJoCo 的 reset/start/freeze 操作映射成真机命令。适配所需的 SDK 关节顺序、正负方向、零点、单位、IMU 安装变换和底层控制频率应以实际硬件接口为准，当前包没有提供这些硬件数据。

策略顺序和训练参数见 `artifacts/policy/irmv_wbc.sdk_manifest.json`。输入为 float32 一维 `proprio[810]`、`root_quat_hist[80]`、`ref_joint_pos[300]`、`ref_root[84]`，输出 `action[25]`。策略 50 Hz；目标角 `q0 + scale * action`，图内已含参考分支。缓冲当前参考延迟 260 ms，断流保持最后参考；真机适配需要实现起始姿态过渡、急停、限位和断流处置。

## 外部 producer 的部署输入（可选）

`irmv-teleop sdk-producer` 需要显式 SDK 源码和构建目录。部署机先安装 SDK 和 CycloneDDS 11.0.1 前缀，再执行：

```bash
IRMV_SDK_SOURCE=/path/to/irmv_humanoid_sdk \
IRMV_SDK_BUILD=/path/to/irmv_humanoid_sdk/build/sim \
  bash scripts/setup_sdk_dds.sh
```

脚本从 SDK IDL 生成 `build/sdk_dds/python`，并从该构建的 `cyclonedds-prefix` 安装同版本 Python binding；不写 SDK 检出，也不改变默认命令的依赖。运行时、应用、回放发布者和 producer 的启动顺序、终端按键、私有 domain/临时端口约束以及完整的 `tests/test_sdk_replay_e2e.py` 命令见 [主运行说明](README.zh-CN.md) 的“作为 SDK 外部 producer 运行（可选）”。

Fake 夹具由冻结策略 manifest 和默认回放首帧生成，包含有效 IMU、25 个顺序关节和按首帧策略命令推导的连续性界；不复制 SDK 的两关节演示夹具。参考使用该首帧的 held 片段而不是行走全片段，因为静态 Fake 反馈无法跟随真实行走；验收目标是外部目标 feed 与显式接管，不是行走或动态可行性。冻结策略在静态反馈上的踝 roll 目标略超训练限位，夹具因此只为该两关节声明策略静态目标包络加余量的 Fake 专用位置范围，其余关节保持训练限位；runtime 检查逻辑和 ONNX 输出均不修改。验收证据为 runtime trace、独立 DDS `ExternalTarget` feed、应用/producer/回放日志和 `summary.json`。只切断回放时 producer、应用和 runtime 都存活，producer 不再发布新目标，runtime 以 `COMMAND_TIMEOUT` 回 Damping，旧 feed 序号不再被采纳；重启回放后 producer 从原进程序号继续发布，但 SDK 不会自动接管，操作员必须回到 Ready 再按 `g` 重新选择。该验收是 SDK Fake 后端采纳，不是物理执行、闭环平衡、真实 Pico 或真机验证。

## 来源与验证范围

固定 run 为 `description_aligned_rubber_hands_s0_20261210`；ONNX 和本体的 SHA256 见 `configs/project.json` 及包内 manifest。名称和三个腕关节正方向对齐 description `42c884a`，根连杆为 `pelvis`；25 主动关节、颈部固定，原 IRMV 连接件、G1 橡胶手、碰撞体、惯量、髋部参考系和 PD 均保留。升级前备份旧 `artifacts/`，旧人体标定需要重新生成。

数值、短时物理闭环、TCP ZMQ、合成 IK 和网页检查见 `reports/validation.json`；这些结果未覆盖真实 Pico 和机器人。训练评估结果保存在控制器仓库的 `deploy/irmv_humanoid_v3_description_20261210/`。

独立安装验证见 `reports/irmv_humanoid_v3_standalone_validation.json`：使用独立 Python 环境和安装后的 Release 归档，旁边没有 PartyMimic 训练目录。固定提交的上游依赖源码复用了本地缓存。

默认回放来自 LAFAN1 经 G1 和 IRMV 重定向，来源为 https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset ，适用 CC BY-NC-ND 4.0 来源条款，不随本仓库代码获得新许可证。机器人和 G1 组件保留各自 provenance；本研究快照不重新声明其网格或权重许可证。
