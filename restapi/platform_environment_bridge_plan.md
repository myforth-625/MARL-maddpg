# Platform 接管 Environment 的 REST 桥接方案

## 目标概述

当前目标不是立刻重写 MADDPG 训练主流程，而是先让 Java `platform` 接管原来 Python `environment.py` 里的环境计算职责。Python 训练端继续保留原有 `main.py` 的训练框架、神经网络创建、经验回放和参数更新逻辑；`restapi` 负责和 platform 通信；`environment.py` 暂时保留，但从“本地仿真环境”逐步改成“训练侧数据适配层”。

核心目标：

```text
platform 负责真实场景、终端、链路、坐标转换、reward 和观测计算
Python 负责 MADDPG 神经网络、动作生成、经验回放和模型训练
restapi 负责 platform 与 Python 之间的数据收发
environment.py 负责最小化适配 main.py 所需的 reset/step/space 接口
```

## 当前设想

### 1. 场景初始化由 platform 完成

正式训练前，先用 Postman 或 platform 后端接口创建一个场景，并初始化终端、无人机、链路、仿真参数等内容。

这一步对应原来 `environment.py` 里的初始化环境逻辑，例如：

- UAV 数量、初始位置和高度
- 用户/终端数量与位置
- 区域大小
- 信道、链路、容量、reward 相关参数
- 经纬度和 ENU 坐标转换
- platform 内部的 `SimTopo`、节点实体、链路实体等运行时状态

也就是说，原来 Python 本地环境负责的“物理世界”和“计算 reward”的部分，后续都由 platform 持有和推进。

### 2. platform 先 POST 初始训练数据给 Python

platform 初始化完成后，先主动向 Python 训练端发送初始状态，至少包括：

- 初始 reward 或 reward 占位值
- 每个 UAV 的初始观测空间 `obs_n`
- 每个 UAV 的当前位置或状态
- 可选的 `episodeId`、`stepIndex`、`timeSlot`
- 可选的 `done_n`、`info_n`

Python 收到这份初始数据后，就可以确定神经网络输入维度，并形成第一次动作输出所需的 `obs_n`。

### 3. Python 给出下一步动作，platform 通过 GET 获取

Python 根据当前 `obs_n` 调用 actor 网络得到 `action_n`，然后把动作缓存在 REST 服务中。

platform 通过 GET 请求从 Python 侧获取动作，例如当前临时接口：

```http
GET /api/v1/maddpg/uav-targets
```

后续可改成更准确的名字：

```http
GET /api/v1/maddpg/actions
```

platform 拿到动作后，推进一个仿真时间片，并在 platform 内部计算新的 reward、UAV 状态、观测空间等。

### 4. platform 再 POST 新状态和 reward

platform 完成一个时间片后，再 POST 新数据给 Python：

```http
POST /api/v1/maddpg/env-feedback
```

后续建议改名为：

```http
POST /api/v1/maddpg/platform-feedback
```

Python 收到后，将其作为 `env.step(action_n)` 的返回结果：

```python
new_obs_n, rew_n, done_n, info_n = env.step(action_n)
```

这样 `main.py` 的训练循环可以尽量少改。

## 是否保留 environment.py

建议保留，但逐步改变职责。

### 保留原因

`main.py` 当前强依赖 `MultiAgentEnv` 的接口：

```python
env = MultiAgentEnv()
obs_shape_n = [env.observation_space[i].shape[0] for i in range(env.num_agents)]
action_shape_n = [env.action_space[i].n for i in range(env.num_agents)]
obs_n = env.reset()
new_obs_n, rew_n, done_n, info_n = env.step(action_n)
```

如果完全删除 `environment.py`，需要同时重写 `main.py` 的训练入口、空间定义、reset/step 调用和经验回放数据组织，改动面会比较大。

所以更稳的做法是：保留 `environment.py`，但让它变成 platform 数据的适配器。

### 新职责

`environment.py` 后续可以只保留这些职责：

- 定义 `num_agents`
- 定义 `observation_space`
- 定义 `action_space`
- 在 `reset()` 中等待或读取 platform 传来的初始 `obs_n`
- 在 `step(action_n)` 中把动作交给 REST 缓存，并等待 platform 回传下一步数据
- 将 platform 回传数据整理成 `main.py` 期望的格式：

```python
obs_n: list[np.ndarray]
rew_n: list[float]
done_n: list[bool]
info_n: dict
```

### 不再负责的内容

这些内容应逐步从 `environment.py` 中移走或停用：

- 本地更新 UAV 坐标
- 本地计算 path loss
- 本地计算 capability
- 本地计算 reward
- 本地维护用户位置和 UAV 关联关系
- 本地推进物理仿真

这些由 platform 负责。

## 建议的训练侧结构

建议拆成三层：

```text
main.py
  只关心训练循环、actor/critic、replay buffer、模型更新

environment.py
  对 main.py 暴露 reset/step/space 接口
  内部不再做环境计算，只等待或读取 platform 数据

restapi/platform_rest_api.py
  对 platform 暴露 HTTP 接口
  接收 platform feedback
  缓存当前 obs/reward/done/info
  缓存 Python actor 生成的 action
```

## 推荐数据流

### 初始化阶段

```text
1. 使用 Postman 或 platform 后端创建场景
2. 使用 platform 后端初始化场景、终端、链路和仿真参数
3. 启动 Python REST 服务
4. platform POST 初始 platform-feedback 到 Python
5. Python 将初始 obs_n 写入缓存
6. main.py 调用 env.reset()
7. environment.py 从缓存读取初始 obs_n 并返回给 main.py
8. main.py 根据 obs_shape_n/action_shape_n 创建神经网络
```

### 每个训练 step

```text
1. main.py 用当前 obs_n 调 actor，得到 action_n
2. main.py 调 env.step(action_n)
3. environment.py 将 action_n 写入 REST 缓存
4. platform GET Python，读取 action_n 或 UAV target
5. platform 推进一个仿真时间片
6. platform 计算 new_obs_n、reward、done、info
7. platform POST platform-feedback 到 Python
8. environment.py 从 REST 缓存读取反馈
9. env.step(action_n) 返回 new_obs_n, rew_n, done_n, info_n
10. main.py 写入 replay buffer 并训练网络
```

## 当前接口约定草案

### platform POST Python：初始状态和每步反馈

临时沿用：

```http
POST /api/v1/maddpg/env-feedback
Content-Type: application/json
```

建议后续改名：

```http
POST /api/v1/maddpg/platform-feedback
Content-Type: application/json
```

推荐请求体：

```json
{
  "episodeId": 0,
  "stepIndex": 0,
  "timeSlot": 0,
  "uavStates": [
    {
      "agentId": "uav-0",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    }
  ],
  "obs_n": [
    [2500.0, 2500.0, 200.0]
  ],
  "reward_n": [0.0],
  "done_n": [false],
  "info_n": {
    "capability": 0.0
  }
}
```

说明：

- `obs_n` 是训练网络真正使用的观测空间。
- `reward_n` 是每个 agent 的奖励；如果 platform 只提供全局 reward，Python 可以复制成每个 agent 一份。
- `uavStates` 用于兼容当前已有 Java DTO，也便于调试位置。
- `done_n` 可以先全部置为 `false`。
- `info_n` 用于放 platform 侧额外指标，例如容量、覆盖率、链路质量等。

### platform GET Python：获取动作

当前已有接口：

```http
GET /api/v1/maddpg/uav-targets
```

当前返回 UAV 目标位置。若动作直接表达为 UAV 目标点，可以继续使用：

```json
{
  "uavStates": [
    {
      "agentId": "uav-0",
      "position": {
        "x": 2600.0,
        "y": 2500.0,
        "z": 200.0
      }
    }
  ]
}
```

如果后续希望更贴近强化学习动作空间，建议新增：

```http
GET /api/v1/maddpg/actions
```

返回：

```json
{
  "episodeId": 0,
  "stepIndex": 0,
  "actions": [
    {
      "agentId": "uav-0",
      "action": [0, 1, 0, 0, 0, 0, 0]
    }
  ]
}
```

## 对 main.py 的最小改动方向

短期内尽量不动训练主循环，保留：

```python
obs_n = env.reset()
action_n = [agent(torch.from_numpy(obs).to(device, torch.float)).detach().cpu().numpy()
            for agent, obs in zip(actors_cur, obs_n)]
new_obs_n, rew_n, done_n, info_n = env.step(action_n)
memory.add(obs_n, np.concatenate(action_n), rew_n, new_obs_n, done_n)
```

需要调整的点：

- `env.reset()` 不再随机初始化本地环境，而是读取 platform 首次 POST 的 `obs_n`。
- `env.step(action_n)` 不再本地更新坐标和 reward，而是把 `action_n` 暂存给 REST，等待 platform POST 回传结果。
- `obs_shape_n` 最好从 platform 初始 `obs_n` 推断，或者先和 platform 约定固定维度。
- `action_shape_n` 暂时仍可沿用当前 `environment.py` 的离散动作空间定义，后续再和 platform 动作格式对齐。



## 对 platform_rest_api.py 的完善目标

### 第一阶段：数据缓存

- 接收 platform POST 的初始状态和反馈。
- 将 `obs_n`、`reward_n`、`done_n`、`info_n` 缓存在 Python 侧。
- 提供线程安全的数据读写，避免 REST 线程和训练线程同时访问出错。
- 保留 `/health`，显示当前是否已经收到 platform 初始状态。

### 第二阶段：动作输出

- 提供一个函数供 `environment.py` 写入 `action_n`。
- platform GET 时读取最近一次 `action_n`。
- 如果 platform 当前只接受 UAV target，则在 Python 侧把动作转换成 UAV target。

### 第三阶段：训练接入

- `environment.py.reset()` 等待初始 feedback。
- `environment.py.step(action_n)` 写入动作并等待下一次 feedback。
- `main.py` 尽量保持原样。
- replay buffer 使用 platform 返回的真实 `obs/reward/done`。

### 第四阶段：命名统一

- 将 `env-feedback` 逐步改成 `platform-feedback`。
- 将 Python 内部变量中的 `env` 概念逐步替换为 `platform_adapter` 或 `platform_env`。
- 保留 `MultiAgentEnv` 类名一段时间，以减少 `main.py` 改动；等链路稳定后再重命名。

## 待做清单

- [ ] 明确 platform 初始 POST 的 JSON 格式，尤其是 `obs_n` 的维度。
- [ ] 明确 platform GET 需要的是离散动作、连续动作，还是 UAV 目标位置。
- [ ] 在 `platform_rest_api.py` 中增加训练数据缓存结构。
- [ ] 在 `platform_rest_api.py` 中增加动作缓存结构。
- [ ] 在 `environment.py` 中增加 platform 模式，先保留本地模式用于回退。
- [ ] 将 `reset()` 改成 platform 模式下读取初始 `obs_n`。
- [ ] 将 `step(action_n)` 改成 platform 模式下发送动作并等待反馈。
- [ ] 处理等待超时，避免 platform 没有回传时训练线程永久阻塞。
- [ ] 将 `reward`、`reward_n`、`rew_n` 命名统一，文档和代码中避免写成 `reword`。
- [ ] 确认 Java 侧 `env-feedback` 接口是否改名为 `platform-feedback`。
- [ ] 确认 Java 侧默认 Python 端口和 Python REST 服务端口一致，当前建议统一为 `8008`。
- [ ] 跑通一轮最小闭环：platform 初始化、POST 初始状态、Python 输出动作、platform GET 动作、platform POST 下一步反馈。

## 推荐迁移顺序

### 第一步：只跑通通信闭环

platform 发送假 `obs_n` 和 `reward_n`，Python 返回固定动作或固定 UAV target。

目标是验证 HTTP 链路和数据格式。

### 第二步：接入 environment.py 适配层

`environment.py` 不再计算 reward，只读取 REST 缓存。

目标是让 `main.py` 仍然可以运行。

### 第三步：接入 actor 输出

Python actor 根据 platform 传来的 `obs_n` 输出动作。

目标是让 platform 真正接收到神经网络给出的动作。

### 第四步：接入 replay buffer 和训练

platform 回传 `new_obs_n` 和 `reward_n` 后，Python 写入经验池并更新 actor/critic。

目标是让训练闭环成立。

### 第五步：清理旧环境计算逻辑

确认 platform 侧计算稳定后，再逐步删除或停用 `environment.py` 中的本地信道、容量、reward 计算。

目标是完成“platform 替换 environment”。

## 当前结论

需要保留 `environment.py`，但它不应该继续承担真实环境计算。它最适合先作为 `main.py` 和 `restapi` 之间的适配层：

```text
main.py 不大改
environment.py 保持 reset/step 接口
restapi 负责 HTTP 通信
platform 负责真实仿真和 reward
```

这个方案改动最小，也最容易分阶段调试。
