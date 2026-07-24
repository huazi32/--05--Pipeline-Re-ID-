# Demo Runbook

这份 Runbook 用于你在答辩、面试或者录屏时快速演示项目。

## 演示目标

在 3 到 5 分钟内让对方看到三件事：

1. 这是一个多智能体安防闭环，不是单点识别脚本。
2. 它能跑真实模型，并输出检测图、告警图和历史记录。
3. 它还具备数据集构建、模型训练和作品集展示能力。

## 演示前准备

先运行真实演示并启动 Dashboard：

```powershell
cd D:\shuziren\zhinengti1
.\start_demo.ps1 -Mode real -Port 8767
```

打开：

```text
http://127.0.0.1:8767
```

## 最顺的演示顺序

### 第一步：一句话介绍项目

你可以直接这样说：

“这是一个面向施工现场安全帽检测的多智能体安防分析平台，我把输入采集、目标检测、告警判定、结果归档和展示拆成了独立模块，并补齐了本地 Dashboard、SQLite 历史记录和训练闭环。”

### 第二步：展示 Dashboard 首页

重点讲这些区域：

- 统计卡片
- 最近告警
- 检测图与告警图
- 历史运行记录
- 事件分布

### 第三步：点开一条告警图

强调两点：

- 系统不只是输出框，还会自动生成高亮告警图
- 这些结果会落到本地目录和数据库里，方便复盘

### 第四步：展示历史查询

```powershell
cd D:\shuziren\zhinengti1
python .\query_events.py --db .\output_real\security_agent.db --limit 10
```

重点讲：

- 告警已经写入 SQLite
- 可以按事件类型、摄像头、严重级别筛选
- 这让项目更像一个产品原型，而不是一次性脚本

### 第五步：补充训练成果

展示这些文件：

- [preview_mosaic.jpg](/D:/shuziren/zhinengti1/datasets/sh17_pseudo_helmet_500/preview_mosaic.jpg)
- [results.png](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/results.png)
- [prediction_example_1.jpg](/D:/shuziren/zhinengti1/portfolio_assets/prediction_example_1.jpg)

这一步的核心说法：

“我没有停在推理演示，还补了一套 500 张伪标注数据集和本地微调流程，让项目具备训练与迭代能力。”

## 面试追问时可以怎么答

### 为什么要用多 Agent

“因为真实安防场景不仅有识别，还需要采集、告警、归档、查询和展示。拆成多个 Agent 后，后续扩展烟火、睡岗、越界这类事件会更容易。”

### 这个项目最像真实工程的地方是什么

“我补了 SQLite 持久化、查询脚本、Dashboard、可视化输出和训练闭环，让它不仅能跑，还能展示、复盘和继续迭代。”

### 数据集为什么是伪标注

“这是为了在本地环境里快速搭一个可训练、可复现的项目闭环。它更适合证明工程能力和训练流程能力，不等同于正式工业级标注数据。”
