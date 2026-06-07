# Python 端给 Java 仿真平台调用的最简 REST 接口

## 当前目标

当前阶段只为了先跑通 Java 仿真平台和 Python 端的 HTTP 调用链路，因此接口尽量简化：

```text
1. Java GET Python：获取每个 UAV 的目标位置
2. Java 根据目标位置推进一个仿真时间片
3. Java POST Python：回传每个 UAV 更新后的位置和奖励值
4. Python 返回 HTTP 200 OK
```

当前实现文件：

```text
maddpg_mAeBS-main/restapi/platform_rest_api.py
```

## 启动方式

```powershell
cd E:\MARL\maddpg_mAeBS-main
python restapi\platform_rest_api.py --host 127.0.0.1 --port 8008
```

如果 Java 不在同一台机器上：

```powershell
python restapi\platform_rest_api.py --host 0.0.0.0 --port 8008
```

健康检查：

```text
GET http://127.0.0.1:8008/health
```

## 初始化调用逻辑

正式接通前，先把初始化链路做成可选骨架：Python REST 服务先启动监听，然后在后台线程调用 Java platform 初始化接口。这样 platform 初始化过程中如果回调 Python，也能收到请求。

### 使用已有场景初始化 platform

如果 platform 数据库里已经有场景，Python 端只需要提供 `scenarioId`：

```powershell
python restapi\platform_rest_api.py `
  --host 127.0.0.1 `
  --port 8008 `
  --platform-base-url http://127.0.0.1:8084 `
  --scenario-id 1
```

启动后的调用顺序：

```text
1. Python 启动 REST 服务，监听 127.0.0.1:8008
2. Python 后台调用 Java platform：
   PUT /Simulation/InitSimulation/{scenarioId}
3. platform 初始化场景、SimTopo、节点、链路和算法实体
4. platform 后续 GET Python /api/v1/maddpg/uav-targets
5. platform 后续 POST Python /api/v1/maddpg/env-feedback
```

### 从 Python 创建场景后初始化

如果后续要由 Python 生成完整场景 JSON，可以先提供一个场景文件：

```powershell
python restapi\platform_rest_api.py `
  --host 127.0.0.1 `
  --port 8008 `
  --platform-base-url http://127.0.0.1:8084 `
  --scenario-json path\to\scenario.json
```

Python 会先调用：

```text
POST /aerial-scenarios
```

拿到返回的 `scenarioId` 后，再调用：

```text
PUT /Simulation/InitSimulation/{scenarioId}
```

如果只想看调用计划，不真正请求 platform：

```powershell
python restapi\platform_rest_api.py `
  --scenario-id 1 `
  --dry-run-platform-init
```

## 当前 TODO

- [x] Python 提供 `GET /api/v1/maddpg/uav-targets`，给 platform 拉取 UAV 目标位置。
- [x] Python 提供 `POST /api/v1/maddpg/env-feedback`，接收 platform 回传状态和奖励。
- [x] Python 增加 `--scenario-id`，支持启动后调用 platform 初始化已有场景。
- [x] Python 增加 `--scenario-json`，预留由 Python 创建 platform 场景的入口。
- [ ] 将 `env-feedback` 逐步改名为 `platform-feedback`，和“platform 替换 environment”的语义统一。
- [ ] 把 Python 原 `environment.reset()` 里的场景参数整理成 platform 的 `AerialScenarioInitParameter` JSON。
- [ ] 将 `uav-targets` 从固定位置改成 MADDPG Actor 推理输出。
- [ ] 在 platform 初始化完成后，明确一个“开始第一个时间片”的触发方式。

## 接口一：获取 UAV 目标位置

### 请求

Java 端不需要传任何数据，直接 GET：

```http
GET /api/v1/maddpg/uav-targets
```

### 响应

Python 端只返回每个 UAV 的位置：

```json
{
  "uavStates": [
    {
      "agentId": "uav-0",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-1",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-2",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-3",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    }
  ]
}
```

### 说明

当前版本中，这 4 个 UAV 的位置是 Python 端固定返回的默认位置：

```text
(2500.0, 2500.0, 200.0)
```

后续接入 MADDPG Actor 后，这个接口可以改成返回模型推理得到的 UAV 目标位置。

## 接口二：回传 UAV 更新后位置和奖励

### 请求

Java 端仿真完一个时间片后，只需要 POST 每个 UAV 更新后的位置和奖励值：

```http
POST /api/v1/maddpg/env-feedback
Content-Type: application/json
```

推荐请求体：

```json
{
  "uavStates": [
    {
      "agentId": "uav-0",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-1",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-2",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    },
    {
      "agentId": "uav-3",
      "position": {
        "x": 2500.0,
        "y": 2500.0,
        "z": 200.0
      }
    }
  ],
  "reward": 175.6
}
```

也兼容下面两种奖励字段名：

```json
{
  "rewardValue": 175.6
}
```

或：

```json
{
  "reward_n": [175.6, 175.6, 175.6, 175.6]
}
```

### 响应

Python 端只返回 HTTP 状态：

```http
HTTP/1.1 200 OK
```

响应体为空，不返回额外 JSON。

## PowerShell 测试命令

### 测试接口一

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8008/api/v1/maddpg/uav-targets" `
  -Method Get
```

### 测试接口二

```powershell
$body = @{
  uavStates = @(
    @{
      agentId = "uav-0"
      position = @{ x = 2500.0; y = 2500.0; z = 200.0 }
    },
    @{
      agentId = "uav-1"
      position = @{ x = 2500.0; y = 2500.0; z = 200.0 }
    },
    @{
      agentId = "uav-2"
      position = @{ x = 2500.0; y = 2500.0; z = 200.0 }
    },
    @{
      agentId = "uav-3"
      position = @{ x = 2500.0; y = 2500.0; z = 200.0 }
    }
  )
  reward = 175.6
} | ConvertTo-Json -Depth 8

Invoke-WebRequest `
  -Uri "http://127.0.0.1:8008/api/v1/maddpg/env-feedback" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

如果返回状态码是 `200`，说明 Python 端已经收到 Java 端回传的位置和奖励。

## 当前最简数据契约

| 方向 | 方法 | 路径 | 请求体 | 响应 |
| --- | --- | --- | --- | --- |
| Java → Python | `GET` | `/api/v1/maddpg/uav-targets` | 无 | `uavStates` |
| Java → Python | `POST` | `/api/v1/maddpg/env-feedback` | `uavStates` + `reward` | HTTP `200 OK` 空响应 |

## 后续扩展

当前版本只用于跑通链路。后续如果要接入真实训练，可以再逐步加入：

- `episodeId`
- `stepIndex`
- `timeSlot`
- `obs_n`
- `reward_n`
- `done_n`
- `info_n`
- 模型推理得到的动态 UAV 目标位置
