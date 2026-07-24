# 作品集 Runbook

这份文档用于把项目整理成“简历可写、GitHub 可放、面试可讲”的展示材料。

## 先看哪里

建议按下面顺序看效果：

1. Dashboard 演示：`http://127.0.0.1:8767`
2. 告警样例图：[alert_sample.jpg](/D:/shuziren/zhinengti1/portfolio_assets/alert_sample.jpg)
3. 检测样例图：[detection_sample.jpg](/D:/shuziren/zhinengti1/portfolio_assets/detection_sample.jpg)
4. 数据集预览图：[dataset_preview.jpg](/D:/shuziren/zhinengti1/portfolio_assets/dataset_preview.jpg)
5. 训练曲线：[training_results.png](/D:/shuziren/zhinengti1/portfolio_assets/training_results.png)
6. 预测样例图：[prediction_example_1.jpg](/D:/shuziren/zhinengti1/portfolio_assets/prediction_example_1.jpg)

## 一键生成作品集素材

```powershell
cd D:\shuziren\zhinengti1
.\refresh_portfolio_assets.ps1
```

生成后的素材都在这里：

- [portfolio_assets](/D:/shuziren/zhinengti1/portfolio_assets)

## 最推荐的展示顺序

如果你要给老师、面试官或者放到 GitHub 首页，建议这样排：

1. 一句话说明项目目标。
2. 一张 Dashboard 总览图。
3. 一张告警高亮图。
4. 一张检测结果图。
5. 一张数据集预览图。
6. 一张训练曲线或混淆矩阵。
7. 一到两张预测样例图。
8. 最后放技术亮点和运行命令。

## 你可以怎么讲

最自然的讲法是三段：

1. 我先做了一个多智能体安防事件闭环，而不是只调一个检测模型。
2. 我补了 500 张 YOLO 伪标注数据集和本地微调流程，让项目具备训练与迭代能力。
3. 我把结果包装成 Dashboard、SQLite 查询和作品集素材，方便演示、复盘和写进简历。

## 最新可展示成果

截至 `2026-07-21`，当前最适合拿来展示的是：

- 数据集：[sh17_pseudo_helmet_500](/D:/shuziren/zhinengti1/datasets/sh17_pseudo_helmet_500)
- 训练运行：[sh17_pseudo_500_resume](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume)
- 导出模型：[helmet_resume_pseudo500_best.pt](/D:/shuziren/zhinengti1/models/helmet_resume_pseudo500_best.pt)
- 训练指标：`Precision 0.493`、`Recall 0.560`、`mAP50 0.500`、`mAP50-95 0.325`

## 面试时最值得强调的三点

1. 你做的是一个带数据、带训练、带展示的完整小型 AI 工程项目。
2. 你不仅接入了模型，还做了持久化、查询接口、可视化输出和一键演示。
3. 你会把一个原型打磨成可以讲述、可以展示、可以复盘的作品。
