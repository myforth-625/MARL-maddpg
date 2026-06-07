# 系统容量计算说明

本文档对应 `environment.py` 当前实现，说明系统容量 `capability` 的参数定义、计算过程，以及它如何作为环境奖励返回给训练程序。

## 1. 总体流程

在环境初始化和每次 `env.step(action_n)` 后，环境都会重新计算系统容量：

```text
无人机位置更新
-> 计算 UAV-UE 路径增益 path_loss
-> 根据最大路径增益建立初始 UAV-UE 关联
-> APC 聚类，形成协作服务簇
-> 计算用户接收功率、SNR、系统容量 capability
-> 将 capability 作为 reward 返回给训练代码
```

对应代码位置：

- `get_path_loss()`：计算 UAV 到用户的路径增益 `path_loss`
- `get_uav_ue_set()`：建立初始 UAV-UE 关联
- `get_capability()`：APC 聚类协作方案下的容量计算
- `get_capability_nocomp()`：非协作对比方案下的容量计算
- `reward()`：直接返回 `self.capability`
- `update()`：每一步动作后重新计算 `self.capability`

## 2. 基本参数定义

| 代码变量 | 含义 | 当前代码取值 | 说明 |
| --- | --- | ---: | --- |
| `num_agents` | 空中基站 / UAV 数量 | `4` | 真正参与环境的智能体数量 |
| `num_users` | 用户数量 | `100` | 用户坐标从 `user_locations_3_100.npy` 读取 |
| `area_width`, `area_height` | 区域宽度和高度 | `6000` | 代码注释表示 6 km x 6 km，坐标单位按 m 理解 |
| `uav_height_min`, `uav_height_max` | UAV 高度范围 | `100`, `300` | 单位按 m 理解 |
| `frequency` | 载波频率 | `30000` | 路损公式中按 MHz 使用，即 30000 MHz = 30 GHz |
| `bandwidth` | 带宽 | `100` | 代码没有做单位换算；若按 MHz 理解，容量数值为 Mbit/s 量级 |
| `noise_power` | 噪声功率 | `3.9810717055349565e-13` | 单位按 W 使用 |
| `transmit_power` | 空中基站发射功率 | `100` | 代码直接按数值 `100` 使用；注释里的 `0 dBm` 与该数值不一致 |
| `num_beams` | 毫米波波束数 | `64` | 用于限制每个簇/基站可同时服务的用户数 |
| `gain_b` | 旁瓣增益 | `0.9` | 非协作干扰项中使用 `gain_b * gain_b` |
| `theta_t`, `theta_r` | 发射端、接收端波束宽度 | `pi / 6` | 单位为弧度 |
| `gain_t`, `gain_r` | 发射端、接收端主瓣增益 | 由公式计算 | 用于有效接收功率 |
| `tp_t`, `tau_t` | 导频开销比例 | `2e-4` | 容量中使用 `(1 - tau_t)` 扣除导频开销 |
| `env_a`, `env_b` | LoS 概率环境参数 | `9.61`, `0.16` | 用于计算视距概率 |
| `yita_l`, `yita_n` | LoS / NLoS 额外损耗 | `1`, `20` | 单位按 dB 理解 |

发射端和接收端主瓣增益由代码计算：

```text
gain_t = (2 - (2 - (1 - cos(theta_t))) * gain_b) / (1 - cos(theta_t))
gain_r = (2 - (2 - (1 - cos(theta_r))) * gain_b) / (1 - cos(theta_r))
```

## 3. 路径增益 `path_loss`

`get_path_loss()` 先计算第 `i` 个 UAV 到第 `j` 个用户的三维距离。

设 UAV 的二维位置为：

```text
(x_i, y_i)
```

高度为：

```text
h_i
```

用户位置为：

```text
(x_j, y_j)
```

则距离为：

```text
d_ij = sqrt((x_i - x_j)^2 + (y_i - y_j)^2 + h_i^2)
```

然后计算仰角，代码中把结果转成角度：

```text
theta_ij = asin(h_i / d_ij) * 180 / pi
```

LoS 概率为：

```text
P_LoS_ij = 1 / (1 + env_a * exp(-env_b * (theta_ij - env_a)))
```

自由空间路径损耗为：

```text
FSPL_ij = 20 * log10(d_ij / 1000) + 20 * log10(frequency) + 32.44
```

这里 `d_ij / 1000` 把距离从 m 转为 km，`frequency` 按 MHz 使用。

LoS 和 NLoS 路损的 dB 形式：

```text
PL_LoS_ij_dB  = FSPL_ij + yita_l
PL_NLoS_ij_dB = FSPL_ij + yita_n
```

转为线性尺度：

```text
PL_LoS_ij  = 10^(PL_LoS_ij_dB / 10)
PL_NLoS_ij = 10^(PL_NLoS_ij_dB / 10)
```

代码中随机生成 `r_ij`，并根据 LoS 概率选择 LoS 或 NLoS：

```text
if r_ij < P_LoS_ij:
    path_loss_ij = 1 / PL_LoS_ij
else:
    path_loss_ij = 1 / PL_NLoS_ij
```

注意：这里变量名叫 `path_loss`，但代码实际保存的是路径损耗的倒数，也就是信道增益 / 路径增益。数值越大，链路越好。

代码中还保留了一个注释掉的期望路径增益写法：

```text
path_loss_ij = 1 / (PL_LoS_ij * P_LoS_ij + PL_NLoS_ij * (1 - P_LoS_ij))
```

当前实际执行的是随机 LoS/NLoS 选择，因此每次重新计算路径增益时会引入随机性。

## 4. 初始 UAV-UE 关联

`get_uav_ue_set()` 中，每个用户选择路径增益最大的 UAV 进行初始关联：

```text
association_j = argmax_i path_loss_ij
```

其中：

- `association_j`：用户 `j` 初始关联的 UAV 编号
- `uav_ue_set[i]`：初始关联到 UAV `i` 的用户索引列表

## 5. APC 聚类协作容量 `get_capability()`

当前训练使用的是 `get_capability()`，即 APC 聚类后的协作容量。

### 5.1 相似度矩阵

代码先计算 UAV 之间的相似度矩阵 `similarity`：

```text
similarity[l][m] = sum_{u in uav_ue_set[m]} path_loss[l][u]
```

含义是：对于初始关联到 UAV `m` 的用户集合，UAV `l` 对这些用户的总体链路质量有多好。

之后使用：

```python
AffinityPropagation().fit(similarity)
```

得到若干 UAV 簇 `clustered_uavs_index`。

### 5.2 簇内用户集合

每个簇包含若干 UAV。簇内用户集合由这些 UAV 初始关联的用户合并得到：

```text
clustered_ue_set[c] = union of uav_ue_set[i], for i in clustered_uavs_index[c]
```

其中：

- `c`：簇编号
- `clustered_uavs_index[c]`：簇 `c` 中的 UAV 列表
- `clustered_ue_set[c]`：簇 `c` 服务的用户列表

### 5.3 波束服务系数 `yita`

设簇 `c` 内需要服务的用户数量为：

```text
ns_c = len(clustered_ue_set[c])
```

代码用 `num_beams` 限制服务能力：

```text
if ns_c > num_beams:
    yita_c = num_beams / ns_c
else:
    yita_c = 1
```

可写成：

```text
yita_c = min(1, num_beams / ns_c)
```

用户 `u` 所在簇的服务系数记为：

```text
yita_u = yita_c
```

代码里对应数组是 `yita1[user_index]`。

### 5.4 用户接收功率

对簇 `c` 中的每个用户 `u`，其接收功率为簇内所有 UAV 的有效接收功率之和：

```text
P_rx_u = sum_{k in clustered_uavs_index[c]} path_loss[k][u] * transmit_power * gain_t * gain_r
```

其中：

- `path_loss[k][u]`：UAV `k` 到用户 `u` 的路径增益
- `transmit_power`：UAV 发射功率
- `gain_t`：发射端主瓣增益
- `gain_r`：接收端主瓣增益

### 5.5 SNR

用户 `u` 的信噪比：

```text
SNR_u = P_rx_u / noise_power
```

如果 `SNR_u == 0`，代码会强制设为：

```text
SNR_u = 0.1
```

同时记录 dB 形式：

```text
SNR_u_dB = 10 * log10(SNR_u)
```

### 5.6 系统容量

用户 `u` 的速率为：

```text
R_u = yita_u * (1 - tau_t) * bandwidth * log2(1 + SNR_u)
```

系统容量为所有用户速率之和：

```text
capability = sum_{u=1}^{num_users} R_u
```

展开后：

```text
capability = sum_{u=1}^{num_users}
    yita_u * (1 - tau_t) * bandwidth * log2(1 + P_rx_u / noise_power)
```

这就是当前训练环境中使用的系统容量公式。

## 6. 非协作对比容量 `get_capability_nocomp()`

`get_capability_nocomp()` 是非聚类、非协作的对比方案。当前主流程没有调用它，但 README 中作为对比公式保留。

每个用户仍然关联路径增益最大的 UAV：

```text
association_j = argmax_i path_loss_ij
```

有用信号路径增益：

```text
p_useful_j = max_i path_loss_ij
```

全部 UAV 到用户 `j` 的路径增益和：

```text
p_all_j = sum_i path_loss_ij
```

干扰路径增益：

```text
p_interference_j = p_all_j - p_useful_j
```

用户 `j` 的 SINR：

```text
SINR_j =
    transmit_power * p_useful_j * gain_t * gain_r
    /
    (p_interference_j * gain_b * gain_b * transmit_power + noise_power)
```

非协作下也考虑波束数限制。对每个 UAV `i`，统计关联用户数：

```text
ns_i = number of users associated with UAV i
```

服务系数：

```text
yita_i = min(1, num_beams / ns_i)
```

用户 `j` 继承其关联 UAV 的服务系数：

```text
yita_j = yita_{association_j}
```

用户速率：

```text
R_j = yita_j * (1 - tau_t) * bandwidth * log2(1 + SINR_j)
```

系统容量：

```text
capability_nocomp = sum_{j=1}^{num_users} R_j
```

## 7. 容量如何返回给训练程序

在 `update()` 中，每一步动作后重新计算：

```python
self.path_loss = self.get_path_loss()
self.uav_ue_set = self.get_uav_ue_set()
self.capability = self.get_capability()
```

在 `reward()` 中，奖励直接等于当前系统容量：

```python
rew = self.capability
return rew
```

在 `step()` 中，环境为每个 agent 收集 reward：

```python
reward_n.append(self._get_reward(agent))
```

因为 `shared_reward = True`，所有 agent 最终得到同一个平均后的全局奖励：

```python
reward = np.mean(reward_n)
reward_n = [reward] * self.num_agents
```

由于每个 agent 的 `reward()` 都返回同一个 `self.capability`，所以这里的平均值仍然等于系统容量本身。

训练入口 `main.py` 中通过下面语句拿到奖励：

```python
new_obs_n, rew_n, done_n, info_n = env.step(action_n)
```

因此，容量并不是单独返回一个变量，而是作为强化学习环境的 `reward` 返回给训练代码。

## 8. 需要注意的实现细节

1. `path_loss` 实际是路径损耗的倒数，即路径增益。代码里越大的 `path_loss` 表示链路越好。
2. 当前 LoS/NLoS 状态通过随机数选择，每次重新计算路径增益可能得到不同信道状态。
3. `bandwidth` 没有从 MHz 转成 Hz，容量数值单位取决于代码里对 `bandwidth=100` 的解释。
4. `transmit_power=100` 与注释中的 `0 dBm` 不一致；实际计算完全按代码数值 `100` 执行。
5. 当前训练使用 `get_capability()`，不是 `get_capability_nocomp()`。
