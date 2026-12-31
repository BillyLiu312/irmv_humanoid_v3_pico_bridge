# Pico → IRMV PartyMimic → MuJoCo 在线仿真

GitHub 包：[`irmv_humanoid_v3_pico_bridge`](https://github.com/BillyLiu312/irmv_humanoid_v3_pico_bridge)。
独立安装和真机接入说明见 [部署指南](irmv_humanoid_v3_DEPLOYMENT.zh-CN.md)。
从 Release 安装部署包后，无需克隆 PartyMimic 训练仓库。当前机器人后端仍为 MuJoCo，IRMV 真机 SDK 适配尚未实现。

本目录用于在没有真实机器人的情况下验证遥操数据链路。已接入现有 25 关节 PartyMimic ONNX，以 CPU MuJoCo 代替下层 SDK；策略运行 50 Hz，物理仿真 200 Hz。浏览器可查看正在运行的物理机器人。

人体标定文件绑定生成时的冻结机器人参数哈希。更换关节轴、限位或手部安装后，需对新本体重新标定；旧版或缺少本体标识的标定文件会被拒绝。合成输入会自动生成当前模型的测试标定。

训练来源固定为 `description_aligned_rubber_hands_s0_20261210`，配套 Release 为 `irmv_humanoid_v3_description_20261210`。名称和三个腕关节正方向对齐云端 description `42c884a`；保留现有 IRMV 连接件与 G1 橡胶手、全身碰撞体、惯量、髋部参考系、限位和 PD 参数。根连杆为 `pelvis`，关节使用云端 `_joint` 名称。`artifacts/` 是冻结资产、策略和默认回放片段，可由 GitHub Release 安装；原工作区也可从相邻 PartyMimic 目录复制，`prepare` 不改原训练目录。

同一批 40 条完整动作只做精确名称/符号转换，441140 帧身体 FK 误差为零，902 处接触采样一致；按原超参数从头训练。不能混用旧名称/方向的参考动作、旧策略或旧人体标定。升级前保留或备份原 `artifacts/`，使用新包重新标定；旧 Release 保留。

```mermaid
flowchart LR
  A[Pico XRoboToolkit / 合成人体点] --> B[GMR IRMV IK]
  C[已有 IRMV NPZ 回放] --> D[ZMQ 参考动作流]
  B --> D
  D --> E[sim2real 在线缓冲与插值]
  E --> F[sim2real supermimic 观测]
  F --> G[现有 PartyMimic ONNX]
  G --> H[MuJoCoRobotIO 位置 PD]
  H --> I[MuJoCo 物理状态]
  I --> F
```

## 现在可以直接运行

在本目录执行：

```bash
bash scripts/setup.sh
bash scripts/demo.sh replay
```

打开日志打印的 `http://localhost:8080`。远端运行时可以转发 8080 端口，或用平台的 HTTP 端口代理。`Ctrl+C` 结束演示。演示包含独立的参考发布进程和物理控制进程，默认会自动启动仿真策略。

`replay` 把已有 IRMV 动作作为实时数据源；若要验证“人体身体点 → IK → 在线缓冲 → ONNX → 物理仿真”整条链路：

```bash
bash scripts/demo.sh synthetic
```

`synthetic` 从已有 IRMV 动作 FK 生成虚拟人体点，再用 GMR 解回 IRMV。它用于检查坐标/张量/网络闭环，是已知目标的自洽检查；不代表真实人体动作已经适配。

网页控制提供 Reset、Start policy 和 Freeze simulation。这里只控制仿真。发生明显高度/倾斜偏差时仿真冻结，先 Reset 再 Start。当前在线初始化把虚拟机器人放到当前参考姿态；真实机器人不能这样重置，后续接 SDK 时需独立设计起始姿态过渡。

## 分进程使用

终端 1，发布现有动作：

```bash
uv run --frozen irmv-teleop publish --source replay --hz 50
```

终端 2，在线物理仿真：

```bash
uv run --frozen irmv-teleop sim --autostart --viewer --port 8080
```

终端 1 可换成 `--source synthetic`。换动作可给发布器添加 `--motion /absolute/path/to/irmv_motion.npz --start 10`。参考 NPZ 必须包含当前策略的严格 25 关节名顺序。

发布器和仿真分机器运行时，发布器在接收 Pico 的 PC 上，仿真可以在本工作区机器：

```bash
uv run --frozen irmv-teleop sim --viewer \
  --connect tcp://<publisher-ip>:28701 \
  --controller-connect tcp://<publisher-ip>:5592
```

需要两台机器之间能够访问发布端 TCP 28701 和 5592。Pico 与 XRoboToolkit PC Service 之间另有其自身的采集连接。

## 作为 SDK 外部 producer 运行（可选）

`irmv-teleop sdk-producer` 让现有冻结策略直接成为 SDK 的外部 producer：Python 进程读取 ZMQ 参考、处理 `RobotState`、运行 ONNX，并在反馈和参考都有效时按既有 50 Hz 主机节拍向独立 topic `irmv/v1/external_target` 发布未授权的 `ExternalTarget`。它不等待 prepare/authorization，不持有 session 或 epoch，也不写 `irmv/v1/joint_command`；SDK 应用只在操作员按键后选择来源并请求接管。producer 进程每次启动生成一个 16 字节随机实例 ID，目标序号在该进程生命周期内单调递增，不因 SDK 选择、断流恢复或 runtime 重启而重置。它不是默认依赖；没有生成类型时原有 `publish`、`sim`、`replay` 命令不受影响。SDK 源码、IDL、topic、QoS 和 runtime 状态机均不修改。

先以显式 SDK 源码和构建目录生成 Python 类型，并安装与 SDK 同一 CycloneDDS 11.0.1 的 Python binding：

```bash
IRMV_SDK_SOURCE=/path/to/irmv_humanoid_sdk \
IRMV_SDK_BUILD=/path/to/irmv_humanoid_sdk/build/sim \
  bash scripts/setup_sdk_dds.sh
```

`IRMV_SDK_BUILD` 用包含 `cyclonedds-prefix` 的构建目录（`build/sim`）；生成类型默认在 `build/sdk_dds/python`，也可用 `IRMV_SDK_DDS_GENERATED` 指定。脚本只写本仓库的生成目录和本仓库 `.venv`，不写 SDK 检出。

手工启动顺序与 SDK 外部 producer 验收一致。运行时和应用使用同一个私有 25 关节 Fake 配置；运行时额外使用 Fake 专用参数：

```bash
# 1. SDK runtime（private domain，loopback/私有 Fake 配置）
robot_runtime --config /absolute/private/run.json --domain 211 \
  --fake-scenario /absolute/private/fake_scenario.json \
  --output-trace /absolute/private/trace.jsonl

# 2. SDK application：本地策略不加载；外部 feed 由应用独立读取
application --config /absolute/private/run.json --domain 211 \
  --locomotion-source none

# 3. 真实回放发布器（端口按需分配，不使用固定主机端口）
uv run --frozen irmv-teleop publish --source replay --hz 50 \
  --motion /absolute/private/replay_held.npz \
  --bind tcp://127.0.0.1:<reference-port> \
  --controller-bind tcp://127.0.0.1:<controller-port>

# 4. producer：参考地址、DDS domain 和 SDK 有序关节名 JSON
uv run --frozen irmv-teleop sdk-producer \
  --connect tcp://127.0.0.1:<reference-port> --domain 211 \
  --layout configs/irmv_fixed_neck.layout.json
```

仓库随附 `configs/irmv_fixed_neck.layout.json`：SDK 顺序的 25 个关节名，对应 `config/irmv_fixed_neck/model.json`，其 `layout_id` 为 `e7b40c9a716e3e478f5705d6e86162600d8c4cace38dd3c0a0c285ec6b916033`。当前策略（`description_aligned_rubber_hands_s0_20261210`）已按同一份机器人描述命名并训练，`policy_joint_names` 与该列表完全一致且顺序相同，因此 producer 只做同名重排和 `layout_id` 校验，不再包含别名或反号映射。换本体或换策略后仍须保证两侧名字集合相同、`layout_id` 匹配，否则 producer 拒绝启动。

测试其他策略时，给 `sdk-producer` 加 `--policy /path/to/candidate.onnx`。优先使用同目录的 `candidate.yaml`；没有时沿用默认部署 YAML，需确认关节顺序和动作缩放一致。不传 `--policy` 时仍使用冻结策略。切换模型时退出 External 后重启 producer。

producer 可以在 SDK 之前或之后启动；参考和反馈未同时有效时它保持沉默。操作端用 SDK 终端：`d` 进入 Damping，`i` 进入 Ready，`g` 从 Ready 请求 External，`d` 停止，`x` 退出。`g` 对当时可见的合格来源只做一次选择：没有来源或来源不唯一时拒绝本次请求并保持 Ready，不会自动重试或触发接管；唯一来源通过 runtime 的当前状态、布局、新鲜度和连续性检查后才进入 External。producer 在接管前也持续发布 feed，所以 SDK 无需等待或重启。

只切断参考发布器时，producer 不再产生新目标，但进程、应用和 runtime 继续运行；runtime 按自身命令时限回退到 Damping（`CommandTimeout`）。参考恢复后 producer 从原进程序号继续发布，SDK 不会自动重新接管；操作员需先回到 Ready，再按 `g` 重新选择。Fake 后端上的采纳只证明 SDK 接受了外部目标，不证明物理执行或平衡。

自动验收（测试自己生成 25 关节 Fake 配置、私有临时目录、私有 DDS domain 和临时 ZMQ 端口）：

```bash
IRMV_SDK_SOURCE=/path/to/irmv_humanoid_sdk \
IRMV_SDK_BUILD=/path/to/irmv_humanoid_sdk/build/sim \
  uv run --frozen python -m pytest -q tests/test_sdk_replay_e2e.py
```

`tests/sdk_fake.py` 从冻结 `artifacts/policy/irmv_wbc.sdk_manifest.json` 和默认回放派生夹具：25 个顺序关节名（SDK 布局为策略顺序的反序，故意不是恒等映射）、真实限位/增益/动作尺度、回放首帧的初始关节角和与 `base_link` 对齐的有效 IMU。参考片段由该首帧保持（held）而成：Fake 反馈是静态的，真实行走参考会在接管前就与它分离，因此验收只要求“冻结回放起点”一致，不把该夹具当作行走或动态可行性。连续性界按冻结策略在该初始状态下的首帧命令及 120 步静态反馈目标包络逐关节推导（包络相对初始姿态的最大偏移 + 0.05 rad，下限 0.1 rad），生产 runtime 的检查逻辑不放松、ONNX 输出不裁剪。

冻结策略在静态反馈上的后续目标会略微超出训练/URDF 的踝 roll 限位（约 ±0.22 rad）。夹具只为 `left_ankle_roll` / `right_ankle_roll` 声明由该策略 120 步静态反馈目标包络加 0.02 rad 余量得到的 Fake 专用位置范围（约 -0.22..0.278 与 -0.22..0.450），其余关节保持训练限位；范围记录在 `fixture.json`。这是 Fake 后端的支持范围，不是真机限位或放松 SDK 运行时逻辑：runtime 仍按声明的范围拒绝越界帧。

可复现证据包括 runtime `--output-trace`、独立 DDS 观察到的 `ExternalTarget` feed、应用/producer/回放日志，以及测试目录下的 `summary.json`；失败的 pytest 临时目录会保留。验收覆盖：SDK 先进入 Ready、producer 后启动且参考未到时保持沉默、无来源时 `g` 被拒绝并保持 Ready、feed 中多帧目标在 `g` 后被 runtime 采纳且目标内容与 feed 一致、只切断回放后三个进程存活且 producer 仍收到递增 `RobotState`、runtime 以 `CommandTimeout` 回 Damping 且 loss 后无新 feed、重启回放不自动接管、人工回到 Ready 后第二次 `g` 采纳新的 feed 序号。以上只证明 SDK Fake 后端采纳目标，不证明物理执行、闭环平衡、真实 Pico 或真机接口。

## 接入真实 Pico，但仍只控制 MuJoCo

在能接收 Pico 的 Linux PC 上安装 XRoboToolkit PC Service，按上游说明佩戴腿部追踪器并完成全身标定。不是只有头显和两个手柄的稀疏控制方案。上游安装文档：

- https://github.com/EGalahad/sim2real/blob/main/docs/getting-started/teleop-x86-64.md
- https://github.com/EGalahad/sim2real/blob/main/docs/getting-started/teleop-onboard-orin.md

本目录可选 SDK 构建脚本（需要系统已有 cmake、C++ 编译器和合适的 XRoboToolkit PC Service）：

```bash
bash scripts/setup_pico_sdk.sh
```

它只在本目录环境中安装输入端 Pico Python binding；没有安装或调用机器人电机 SDK。JetPack 5 的 aarch64 gRPC 仍需按上游专用说明准备。若接收机已经有兼容的 `xrobotoolkit_sdk`，也可将它安装到本目录 `.venv`。

首次采集 IRMV 标定，`--height` 填操作者实测身高（米）：

```bash
uv run --frozen irmv-teleop calibrate-pico --height 1.75
```

启动后先倒计时 3 秒，利用这段时间站直、双腿伸直、双臂自然伸直下垂、手指朝地。倒计时结束后保持静止，程序采集 60 个新帧。标定目标的双肘为 +90°；用旧的前臂向前姿态采集过的操作者需要重新标定。

成功后生成 `configs/xrobot_to_irmv.calibrated.json` 和原始标定身体点记录。标定基于统一身高比例和逐点偏移，真实人体的手脚精度及支撑接触仍需观察调整，尚未实测。

接收端开始发布：

```bash
uv run --frozen irmv-teleop publish --source pico --hz 50 --viewer --port 8081
```

8081 在动作流暂停时也会显示实时重定向；按手柄 `X` 才开始发送可供接管的参考。

`publish` 只在追踪或 X 状态变化时提示：`NO BODY DATA` 表示没收到新骨架，`PREVIEW ONLY` 表示已有骨架但参考流暂停，`LIVE` 表示正在发布参考帧。
`sdk-producer` 默认只输出状态变化和错误；看到 `STREAMING` 表示已开始写 DDS 目标，不代表 SDK 已接管。若需要逐类诊断事件和时间戳，给 `sdk-producer` 加 `--log-format json`。

仿真端运行前面的 `sim` 命令。先检查 8081 页面中的重定向参考，再按 `X` 放开动作流，按 `A` 将仿真初始化到当前参考，按 `A+B` 开启策略。`B` 在本沙盒中冻结仿真；网页也可进行 Reset、Start 和 Freeze。Pico 模式默认不自动启动策略。当前机器人末端为固定橡胶手，扳机不会改变手部自由度。

真实 Pico 输入目前尚未连接验证。本目录会拒绝把 `synthetic` 生成的标定用于真实 Pico。

## 时间和数据约定

- 复用 `EGalahad/sim2real` 的 `RealtimeMotionBuffer` 和 `supermimic.*` 观测实现。
- 输入 ONNX：`proprio[810]`、`root_quat_hist[80]`、`ref_joint_pos[300]`、`ref_root[84]`，均为 float32，无 batch 维；输出 `action[25]`。
- SDK 边界仍为 `read_state()` / `write_command(q_target, dq_target, tau_ff, kp, kd)`。当前唯一后端是 `MuJoCoRobotIO`。
- 目标角 `q0+scale*action`；ONNX 已含参考分支，不再额外加参考角；前一动作反馈保存完整 action。
- 四元数 wxyz；姿态/角速度对应 `pelvis`，参考和实机历史逐帧同步。真实根部位置/线速度不会输入策略。
- 参考输入需连续 12 帧 f..f+11。在线缓冲使用当前 YAML 步号 -1..10，按 50 Hz 加默认 40 ms 容差，step 0 延迟 240 ms，当前参考 f 延迟 260 ms。实际网络、采集和计算另有开销；没有未来动作预测。
- 发布器掉线后复用上游的最后一帧保持逻辑；参考停止不代表策略停止，物理闭环可能仍会失败。重连段使用上游 xy/yaw 连续性处理。
- Pico 重定向纯 IK 没有支撑接触/动力学约束；不能据此保证任意真人动作都能被当前策略跟踪。
- 仿真保留位置执行器的隐式 PD、50 Nm 模型力矩限制和原本关节参数；没有外部弹簧或固定根部。30 rad/s 是模型配置值，未被当成硬速度裁剪。

## 离线与网络验证

```bash
uv run --frozen python scripts/validate.py --video
```

验证包括数值样例、历史/动作反馈/时间索引、PD 力矩饱和、错误数据拒绝、断流保持、合成 IK 恢复、10 秒直接及缓冲回放、独立进程真实 TCP ZMQ、浏览器服务 HTTP。报告为 `reports/validation.json`，预览为 `reports/walk_preview.mp4`。

单独运行快速回放：

```bash
uv run --frozen irmv-teleop replay --seconds 10
uv run --frozen irmv-teleop replay --seconds 10 --online-buffer
uv run --frozen irmv-teleop replay --seconds 6 --video --output reports/walk_preview.json
```

本次结果和限制见 `reports/validation.json`。测试通过仅说明选定数据的接口和短时仿真闭环；没有覆盖整套动作库、真实 Pico 输入或实机 SDK。

## 目录与依赖来源

| 路径 | 用途 |
|---|---|
| `configs/project.json` | 固定训练 run、策略哈希、上游提交、默认端口 |
| `configs/xrobot_to_irmv.synthetic.json` | 仅供自动验证的虚拟人体标定 |
| `src/irmv_teleop/` | IRMV 模型、MuJoCoRobotIO、策略、重定向和发布入口 |
| `external/sim2real/` | 上游源码，固定提交 bb9ceee |
| `external/GMR/` | 上游 GMR，固定提交 235b055 |
| `patches/` | 上游本地适配补丁，可复现，未推送上游 |
| `artifacts/` | 本目录内复制的冻结机器人和策略、带地面的场景 |
| `reports/` | 自动验证、日志、轨迹和预览 |

上游小补丁仅将无关模型/离线数据/torch 依赖改为按需导入，以便纯 CPU 在线仿真不下载 H2 模型或安装训练框架。在线缓冲的本地子类额外严格校验 IRMV 名称/数值，并保留一个插值边界样本。完整 Python 依赖固定在 `uv.lock`，与 PartyMimic 的训练 `.venv` 独立。


## 历史 2026-12-08 v1.2 验证与可视化

历史 v1.2 Release 使用当时的冻结本体和 ONNX：前臂关节名为 `forearm_pitch`，腰部 ±20°、双侧前臂 yaw ±135.7°、pitch ±65.7°。每侧保留 IRMV 连接件 0.075654 kg，只加对应 G1 橡胶手 0.170 kg；零位掌心相对，无额外旋转。

`uv run --frozen python scripts/validate.py --video` 检查 ONNX golden sample、模型哈希、缓冲和历史、PD、合成 IK、TCP 流与网页。完成后运行 `uv run --frozen python scripts/render_bridge_validation.py` 导出四条实际桥接路径的并排视频；当前版本输出到 `reports/<run_id>_visualization/index.html`，历史记录位于原 v1.2 的归档目录。

新版本同时校验 ONNX 与 URDF/MJCF/参数哈希，防止旧模型和新策略混用。更换本体后需要重新做人体标定。已有 v1 artifact 目录需先移走或备份，再运行新版本 setup；旧 Release 保留。真实 Pico 和真机不在本轮仿真验证范围内。
