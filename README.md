# MATLAB 智能控制实验

从阶跃响应到模糊控制、神经网络辨识与遗传算法优化。每个入口可以单独执行，所有结果均来自仿真。

![PID 参数对照](docs/fig2_PID阶跃响应对比.png)

## 快速复现 PID 对照

在 MATLAB 中将当前目录设为仓库根目录，执行 `exp4_genetic`。脚本对 PID 参数和模糊规则分别做搜索，生成四张图和 `exp4_results.mat`。

| 参数 | 超调量 | ±2% 调节时间 | ITAE |
| --- | ---: | ---: | ---: |
| 经验参数 | 21.81% | 7.89 s | 0.6323 |
| 遗传算法 | 6.95% | 8.90 s | 0.4295 |

目标函数最小化时间加权绝对误差积分（ITAE）。这组参数的超调量更小，但进入并保持在 ±2% 误差带内慢了 1.01 秒。

## 实验入口

| 直接在 MATLAB 命令行运行 | 内容 |
| --- | --- |
| `exp1_control_principle` | 创建两份 Simulink 模型并绘制系统响应 |
| `exp2_fuzzy_control` | Mamdani 模糊控制器、规则与响应对照 |
| `exp3_neural` | 手写 BP 网络与 ARX 辨识对比、单神经元自适应控制 |
| `exp4_genetic` | 遗传算法优化 PID 参数和模糊规则表 |

本地复核环境为 MATLAB R2023b。运行全部实验需要 Simulink、Control System Toolbox 和 Fuzzy Logic Toolbox。脚本会在所在目录生成并更新同名结果文件，请将需要保留的旧结果另存。`docs/` 中附有原实验的[模糊控制对照图](docs/fig4_模糊阶跃响应对比.png)。
