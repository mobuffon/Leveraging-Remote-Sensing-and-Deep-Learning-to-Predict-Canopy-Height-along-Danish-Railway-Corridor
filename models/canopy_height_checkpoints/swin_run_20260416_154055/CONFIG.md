# Swin-B frozen + decoder run

## Data
- gt_suffix: 10m
- seed: 42

## Training
{'epochs': 40, 'batch_size': 4, 'lr': 0.001, 'weight_decay': 0.0001, 'patience': 8, 'loss_fn': 'l1', 'scheduler': 'cosine', 'mixed_precision': True, 'val_max_batches': 32, 'gradient_clip': 1.0}

## Test metrics
{'MAE': 1.0591511726379395, 'RMSE': 2.377380984563509, 'ME': -0.252851277589798, 'R2': 0.7086642980575562, 'MAE_veg': 3.449038505554199}
