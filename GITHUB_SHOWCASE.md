# GitHub 展示建议

这份文档用于把仓库首页整理成更像“作品”而不是“作业目录”。

## 推荐首页结构

建议 README 首页按这个顺序排：

1. 项目一句话介绍
2. 一张 Dashboard 总览图
3. 项目亮点
4. 一张告警图和一张检测图
5. 数据集与训练结果
6. 快速运行命令
7. 简历亮点和后续规划

## 首页开头示例

你可以直接参考这个风格：

> 一个面向施工现场安全帽检测的多智能体安防分析项目，支持图像流输入、YOLO 推理、告警归档、SQLite 持久化、本地 Dashboard 展示以及 YOLO 数据集构建与模型微调。

## 最值得放到首页的素材

- [architecture_diagram.png](/D:/shuziren/zhinengti1/portfolio_assets/architecture_diagram.png)
- [alert_sample.jpg](/D:/shuziren/zhinengti1/portfolio_assets/alert_sample.jpg)
- [detection_sample.jpg](/D:/shuziren/zhinengti1/portfolio_assets/detection_sample.jpg)
- [dataset_preview.jpg](/D:/shuziren/zhinengti1/portfolio_assets/dataset_preview.jpg)
- [training_results.png](/D:/shuziren/zhinengti1/portfolio_assets/training_results.png)

## 首页里建议写出的硬信息

截至 `2026-07-21`，可以明确写出这些结果：

- 构建了 `500` 张安全帽检测 YOLO 伪标注数据集
- 完成 `350/75/75` 的 `train/val/test` 切分
- 在 CPU 环境完成 10 epoch 本地微调
- 测试集达到 `Precision 0.493`、`Recall 0.560`、`mAP50 0.500`、`mAP50-95 0.325`

## 不要只写“用了什么”

比起只堆技术栈，更重要的是体现这些能力：

- 会做系统拆分，而不是只会调模型
- 会做数据集与训练闭环
- 会做可展示的工程化交付

## 最后放什么

README 最后建议补上：

- 一键运行命令
- 训练命令
- 作品集素材说明
- 未来可扩展方向，比如 WebSocket 推送、多摄像头调度、异步任务队列
