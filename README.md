# 安防智能体多 Agent 事件分析平台

一个面向施工现场安全帽检测的多智能体项目，覆盖 `采集 -> 检测 -> 告警 -> 归档 -> 查询 -> Dashboard 展示 -> 数据集构建 -> 模型微调` 的完整闭环。

## 项目概览

这个项目不只是“调一个检测模型”，而是把真实业务里常见的几段能力串成了一条可运行、可展示、可写进简历的工程链路：

- 多智能体拆分：将视频采集、目标检测、告警判定、结果归档拆成独立 Agent。
- 双模式推理：支持 `metadata` 模拟模式和 `ultralytics` 本地模型推理模式。
- 数据闭环：支持 YOLO 数据集构建、伪标注、模型微调和效果评估。
- 展示闭环：支持 SQLite 持久化、本地 Dashboard、查询脚本和作品集素材导出。

## 项目效果

### 架构图

![架构图](portfolio_assets/architecture_diagram.png)

### 告警与检测示例

![告警示例](portfolio_assets/alert_sample.jpg)
![检测示例](portfolio_assets/detection_sample.jpg)

### 数据集与训练结果

![数据集预览](portfolio_assets/dataset_preview.jpg)
![训练曲线](portfolio_assets/training_results.png)

## 最新成果

当前仓库内最值得展示的一版成果生成于 `2026-07-21`：

- 500 张安全帽检测伪标注数据集：[datasets/sh17_pseudo_helmet_500](datasets/sh17_pseudo_helmet_500)
- 数据集切分：`train 350 / val 75 / test 75`
- 正样本与背景图分布：`400 / 100`
- 最新训练结果：[training_runs/sh17_pseudo_500_resume](training_runs/sh17_pseudo_500_resume)
- 导出模型：[models/helmet_resume_pseudo500_best.pt](models/helmet_resume_pseudo500_best.pt)
- 测试指标：
  - `Precision`: `0.493`
  - `Recall`: `0.560`
  - `mAP50`: `0.500`
  - `mAP50-95`: `0.325`

## 核心亮点

### 1. 多智能体架构

- `VideoCaptureAgent` 负责采集和帧组织。
- `DetectionAgent` 负责目标检测和模型后端适配。
- `AlertAgent` 负责告警判定和事件去重。
- `ReportAgent` 负责报告、可视化和归档输出。

### 2. 工程化交付

- 将结果写入 SQLite，支持历史事件检索。
- 提供本地 Dashboard 查看告警、检测图、统计卡片和运行历史。
- 提供 CLI 查询工具和一键演示脚本，方便答辩、录屏和面试展示。

### 3. 训练闭环

- 支持基于公开图像源构建 YOLO 格式数据集。
- 支持伪标注、样本筛选、训练/验证/测试切分。
- 支持本地微调、测试评估、预测样例导出和作品集素材刷新。

## 快速开始

### 运行真实演示并启动 Dashboard

```powershell
cd D:\shuziren\zhinengti1
.\start_demo.ps1 -Mode real -Port 8767
```

浏览器打开：

```text
http://127.0.0.1:8767
```

### 只启动 Dashboard

```powershell
cd D:\shuziren\zhinengti1
.\start_demo.ps1 -Mode real -Port 8767 -DashboardOnly
```

### 查询最近告警

```powershell
cd D:\shuziren\zhinengti1
python .\query_events.py --db .\output_real\security_agent.db --limit 10
```

## 数据集与训练

### 构建 500 张伪标注数据集

```powershell
cd D:\shuziren\zhinengti1
python .\build_sh17_pseudo_dataset.py --output .\datasets\sh17_pseudo_helmet_500 --download-dir .\.cache\sh17_images_500 --target-images 500 --max-downloads 2000 --conf 0.2 --background-cap 100 --max-side 800 --timeout 12
```

### 训练最新模型

```powershell
cd D:\shuziren\zhinengti1
python .\train_helmet_model.py --data .\datasets\sh17_pseudo_helmet_500\data.yaml --project .\training_runs --name sh17_pseudo_500_resume --epochs 10 --imgsz 640 --batch 8 --device cpu --workers 0 --clean --predict --export-best .\models\helmet_resume_pseudo500_best.pt
```

### 刷新作品集素材

```powershell
cd D:\shuziren\zhinengti1
.\refresh_portfolio_assets.ps1
```

## 仓库结构

```text
zhinengti1/
|-- config/
|-- dashboard/
|-- datasets/
|-- models/
|-- portfolio_assets/
|-- sample_media/
|-- src/security_agents/
|   |-- agents/
|   |-- config.py
|   |-- dashboard_data.py
|   |-- pipeline.py
|   |-- repository.py
|   `-- visualization.py
|-- tests/
|-- run_demo.py
|-- serve_dashboard.py
|-- query_events.py
|-- build_sh17_pseudo_dataset.py
|-- train_helmet_model.py
`-- refresh_portfolio_assets.ps1
```

## 推荐查看入口

- 项目简历稿：[RESUME_PROJECT.md](RESUME_PROJECT.md)
- 求职材料中文版：[求职材料_中文版.md](求职材料_中文版.md)
- 作品集说明：[PORTFOLIO_RUNBOOK.md](PORTFOLIO_RUNBOOK.md)
- 训练说明：[TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md)
- Demo 话术：[DEMO_RUNBOOK.md](DEMO_RUNBOOK.md)
- GitHub 展示建议：[GITHUB_SHOWCASE.md](GITHUB_SHOWCASE.md)

## 为什么这个项目适合写进简历

1. 它体现的是完整系统设计，而不只是单点模型推理。
2. 它包含数据集构建、伪标注、YOLO 微调和效果评估。
3. 它补齐了 Dashboard、SQLite、查询工具和展示素材，具备较强的作品集表达能力。

## 开源协议

本项目当前采用 [MIT License](LICENSE)。
如果你想改成更严格的开源协议，我可以继续帮你切换成 Apache-2.0、GPL-3.0 或 BSD-3-Clause。
