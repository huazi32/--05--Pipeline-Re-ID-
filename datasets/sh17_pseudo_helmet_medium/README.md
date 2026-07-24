# SH17 Pseudo Helmet Dataset

This dataset was built from the public SH17 Pexels URL list and pseudo-labeled with the local helmet detection model.

## Classes

- `with_helmet`
- `without_helmet`

## Notes

- Images come from the SH17 public source URL list.
- Labels are model-generated pseudo labels, not official SH17 ground truth.
- This is suitable for project demo training and iterative fine-tuning.

## Train

```powershell
python .\train_helmet_model.py --data .\datasets\sh17_pseudo_helmet_medium\data.yaml --clean --predict
```
