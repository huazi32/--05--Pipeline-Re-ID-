# 训练 Runbook

这份文档用于说明当前项目中的“数据集构建 -> 模型训练 -> 结果查看”流程。

## 当前最推荐的数据集

- 数据集目录：[sh17_pseudo_helmet_500](/D:/shuziren/zhinengti1/datasets/sh17_pseudo_helmet_500)
- 配置文件：[data.yaml](/D:/shuziren/zhinengti1/datasets/sh17_pseudo_helmet_500/data.yaml)
- 预览图：[preview_mosaic.jpg](/D:/shuziren/zhinengti1/datasets/sh17_pseudo_helmet_500/preview_mosaic.jpg)

## 数据集摘要

基于 `2026-07-21` 构建结果：

- 总图片数：`500`
- 切分：`train 350`、`val 75`、`test 75`
- 正样本图：`400`
- 背景图：`100`
- 类别：`with_helmet`、`without_helmet`
- 标签来源：本地头盔检测模型生成的伪标注

## 重建数据集

```powershell
cd D:\shuziren\zhinengti1
python .\build_sh17_pseudo_dataset.py --output .\datasets\sh17_pseudo_helmet_500 --download-dir .\.cache\sh17_images_500 --target-images 500 --max-downloads 2000 --conf 0.2 --background-cap 100 --max-side 800 --timeout 12
```

如果你想完全重来并清空旧输出：

```powershell
cd D:\shuziren\zhinengti1
python .\build_sh17_pseudo_dataset.py --clean --output .\datasets\sh17_pseudo_helmet_500 --download-dir .\.cache\sh17_images_500 --target-images 500 --max-downloads 2000 --conf 0.2 --background-cap 100 --max-side 800 --timeout 12
```

## 当前最推荐的训练命令

```powershell
cd D:\shuziren\zhinengti1
python .\train_helmet_model.py --data .\datasets\sh17_pseudo_helmet_500\data.yaml --project .\training_runs --name sh17_pseudo_500_resume --epochs 10 --imgsz 640 --batch 8 --device cpu --workers 0 --clean --predict --export-best .\models\helmet_resume_pseudo500_best.pt
```

## 当前训练结果

- 训练目录：[sh17_pseudo_500_resume](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume)
- 导出权重：[helmet_resume_pseudo500_best.pt](/D:/shuziren/zhinengti1/models/helmet_resume_pseudo500_best.pt)
- 训练日期：`2026-07-21`
- 测试指标：
  - `Precision`: `0.493`
  - `Recall`: `0.560`
  - `mAP50`: `0.500`
  - `mAP50-95`: `0.325`

## 训练后优先查看的文件

- 训练曲线：[results.png](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/results.png)
- 混淆矩阵：[confusion_matrix.png](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/confusion_matrix.png)
- 训练摘要：[training_summary.json](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/training_summary.json)
- 测试评估目录：[test_eval](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/test_eval)
- 预测样例目录：[predictions](/D:/shuziren/zhinengti1/training_runs/sh17_pseudo_500_resume/predictions)

## 面试时可以怎么说

“我补了一套从公开图像源构建伪标注数据集、再到 YOLO 微调和效果评估的训练闭环。虽然这不是大规模正式 benchmark，但能证明我不仅会调用模型，还能处理数据集、训练、指标解读和交付包装。”

## 下一步提升建议

1. 增加更多真实安全帽场景，降低伪标注噪声。
2. 为 `with_helmet` 和 `without_helmet` 做更均衡的采样。
3. 在有 GPU 的环境下增加 epoch、调参并做更稳定的对比实验。
