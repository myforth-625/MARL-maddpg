# 1. 启动 Python MADDPG 训练端

记得配置为全部的本地端口：例如 http://127.0.0.1:8008

进入 Python 项目目录：

```powershell
cd E:\MARL\maddpg_mAeBS-main
```

普通本地环境训练：

```powershell
python algorithm\main.py
```

与 platform 联调时，使用 platform 模式：

```powershell
python algorithm\main.py --use-platform --rest-host 127.0.0.1 --rest-port 8008 --feedback-timeout 600 --scenario-id 2 python algorithm\main.py --use-platform --rest-host 127.0.0.1 --rest-port 8008 --feedback-timeout 600 --scenario-id 2 --auto-continue-simulation--auto-continue-simulation
```

说明：

- `--use-platform`：启用 platform 接管环境计算。
- `--rest-port 8008`：Python 训练端 REST 服务端口。
- `--scenario-id 2`：platform 中已经创建并初始化的场景 ID，需要按实际场景修改。
- `--auto-continue-simulation`：Python actor 生成动作后，自动调用 platform 的继续仿真接口。

Python 训练端启动后，会等待 platform 或 Postman 先 POST 一次初始状态：

```text
POST http://127.0.0.1:8008/api/v1/maddpg/env-feedback
```

最小请求体：

```json
{
  "uavStates": [
    {"agentId": "uav-0", "position": {"x": 2500.0, "y": 2500.0, "z": 200.0}},
    {"agentId": "uav-1", "position": {"x": 2500.0, "y": 2500.0, "z": 200.0}},
    {"agentId": "uav-2", "position": {"x": 2500.0, "y": 2500.0, "z": 200.0}},
    {"agentId": "uav-3", "position": {"x": 2500.0, "y": 2500.0, "z": 200.0}}
  ],
  "reward": 0.0
}
```

检查 Python REST 桥状态：

```text
GET http://127.0.0.1:8008/health
```

platform 获取 Python 生成的 UAV 目标位置：

```text
GET http://127.0.0.1:8008/api/v1/maddpg/uav-targets
```

如果不使用 `--auto-continue-simulation`，可以手动发一次继续仿真请求：

```powershell
cd E:\MARL\maddpg_mAeBS-main
python restapi\continue_platform_simulation.py --base-url http://127.0.0.1:8084 --scenario-id 2
```

等价于请求：

```text
PUT http://127.0.0.1:8084/Simulation/ContinueSimulation/2
```
