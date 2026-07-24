# Security Agent MVP

一个面向施工现场安全帽检测的多智能体项目，覆盖 `采集 -> 检测 -> 告警 -> 归档 -> 查询 -> Dashboard 展示` 的完整闭环。

## Highlights

- Multi-agent pipeline: split capture, detection, alerting, reporting, and visualization into independent agents for easier extension.
- Dual inference modes: supports both `metadata` mock mode and `ultralytics` local model inference.
- End-to-end engineering: includes SQLite persistence, local dashboard, CLI query tools, generated reports, and visual outputs.
- Training workflow: supports building a YOLO-format dataset, fine-tuning a helmet detector, and exporting portfolio-ready metrics and samples.

## Latest Result

The latest local training package was generated on `2026-07-21`.

- Dataset: [datasets/sh17_pseudo_helmet_500](datasets/sh17_pseudo_helmet_500)
- Dataset split: `train 350 / val 75 / test 75`
- Positive/background image split: `400 / 100`
- Training run: [training_runs/sh17_pseudo_500_resume](training_runs/sh17_pseudo_500_resume)
- Exported model: [models/helmet_resume_pseudo500_best.pt](models/helmet_resume_pseudo500_best.pt)
- Test metrics:
  - `Precision`: `0.493`
  - `Recall`: `0.560`
  - `mAP50`: `0.500`
  - `mAP50-95`: `0.325`

## Quick Start

Run the real demo and start the dashboard:

```powershell
cd D:\shuziren\zhinengti1
.\start_demo.ps1 -Mode real -Port 8767
```

Open:

```text
http://127.0.0.1:8767
```

Run dashboard only:

```powershell
cd D:\shuziren\zhinengti1
.\start_demo.ps1 -Mode real -Port 8767 -DashboardOnly
```

Query recent alerts:

```powershell
cd D:\shuziren\zhinengti1
python .\query_events.py --db .\output_real\security_agent.db --limit 10
```

## Dataset And Training

Build the 500-image pseudo-labeled dataset:

```powershell
cd D:\shuziren\zhinengti1
python .\build_sh17_pseudo_dataset.py --output .\datasets\sh17_pseudo_helmet_500 --download-dir .\.cache\sh17_images_500 --target-images 500 --max-downloads 2000 --conf 0.2 --background-cap 100 --max-side 800 --timeout 12
```

Train on the dataset:

```powershell
cd D:\shuziren\zhinengti1
python .\train_helmet_model.py --data .\datasets\sh17_pseudo_helmet_500\data.yaml --project .\training_runs --name sh17_pseudo_500_resume --epochs 10 --imgsz 640 --batch 8 --device cpu --workers 0 --clean --predict --export-best .\models\helmet_resume_pseudo500_best.pt
```

Refresh the showcase assets:

```powershell
cd D:\shuziren\zhinengti1
.\refresh_portfolio_assets.ps1
```

## Where To Look

- Demo launcher: [start_demo.ps1](start_demo.ps1)
- Dataset preview: [datasets/sh17_pseudo_helmet_500/preview_mosaic.jpg](datasets/sh17_pseudo_helmet_500/preview_mosaic.jpg)
- Training curve: [training_runs/sh17_pseudo_500_resume/results.png](training_runs/sh17_pseudo_500_resume/results.png)
- Confusion matrix: [training_runs/sh17_pseudo_500_resume/confusion_matrix.png](training_runs/sh17_pseudo_500_resume/confusion_matrix.png)
- Portfolio assets: [portfolio_assets](portfolio_assets)
- Resume project notes: [RESUME_PROJECT.md](RESUME_PROJECT.md)

## Repository Layout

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

## Core Docs

- [RESUME_PROJECT.md](RESUME_PROJECT.md)
- [PORTFOLIO_RUNBOOK.md](PORTFOLIO_RUNBOOK.md)
- [TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md)
- [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md)
- [GITHUB_SHOWCASE.md](GITHUB_SHOWCASE.md)

## Why This Repo Is Resume-Ready

1. It demonstrates multi-agent system design instead of a single inference script.
2. It includes dataset construction, pseudo-labeling, YOLO fine-tuning, and evaluation.
3. It packages the result into a dashboard, query tools, and portfolio assets that are easy to demo.
