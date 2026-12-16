# ANN design study (feature set B)

## Architecture ablation (5 seeds)

| Configuration | Parameters | Val PR-AUC | Val ROC-AUC | Best epoch |
|---|---|---|---|---|
| Linear (no hidden layer) | 82 | 0.4268 ± 0.0007 | 0.8275 | 22 |
| 32 [MLP-A] | 2,657 | 0.4605 ± 0.0019 | 0.8414 | 16 |
| 32, dropout 0.3 | 2,657 | 0.4575 ± 0.0018 | 0.8412 | 27 |
| 64 | 5,313 | 0.4633 ± 0.0017 | 0.8420 | 13 |
| 64, dropout 0.3 | 5,313 | 0.4621 ± 0.0007 | 0.8422 | 22 |
| 64-32 | 7,361 | 0.4635 ± 0.0011 | 0.8423 | 10 |
| 64-32, dropout 0.3 [MLP-B] | 7,361 | 0.4611 ± 0.0007 | 0.8418 | 12 |
| 128-64, dropout 0.3 | 18,817 | 0.4637 ± 0.0012 | 0.8424 | 10 |
| 256-128-64, dropout 0.3 | 62,209 | 0.4651 ± 0.0016 | 0.8427 | 9 |

## Training ablation on MLP-B (5 seeds)

| Configuration | Parameters | Val PR-AUC | Val ROC-AUC | Best epoch |
|---|---|---|---|---|
| MLP-B as proposed | 7,361 | 0.4611 ± 0.0007 | 0.8418 | 12 |
| learning rate 0.0003 | 7,361 | 0.4613 ± 0.0013 | 0.8420 | 33 |
| learning rate 0.003 | 7,361 | 0.4612 ± 0.0016 | 0.8414 | 12 |
| dropout 0.1 | 7,361 | 0.4631 ± 0.0013 | 0.8420 | 13 |
| dropout 0.5 | 7,361 | 0.4575 ± 0.0009 | 0.8411 | 17 |
| weight decay 1e-05 | 7,361 | 0.4625 ± 0.0013 | 0.8421 | 18 |
| weight decay 0.0001 | 7,361 | 0.4619 ± 0.0011 | 0.8423 | 16 |
| no class weight | 7,361 | 0.4614 ± 0.0017 | 0.8408 | 19 |
| square-root class weight | 7,361 | 0.4633 ± 0.0010 | 0.8420 | 17 |

## Tuning MLP-A (3 seeds)

| Configuration | Parameters | Val PR-AUC | Val ROC-AUC | Best epoch |
|---|---|---|---|---|
| MLP-A dropout=0.0, {'lr': 0.0003, 'weight_decay': 0.0} | 2,657 | 0.4604 ± 0.0006 | 0.8410 | 35 |
| MLP-A dropout=0.0, {'lr': 0.0003, 'weight_decay': 1e-05} | 2,657 | 0.4603 ± 0.0005 | 0.8410 | 35 |
| MLP-A dropout=0.0, {'lr': 0.0003, 'weight_decay': 0.0001} | 2,657 | 0.4607 ± 0.0003 | 0.8412 | 39 |
| MLP-A dropout=0.0, {'lr': 0.001, 'weight_decay': 0.0} | 2,657 | 0.4602 ± 0.0025 | 0.8413 | 15 |
| MLP-A dropout=0.0, {'lr': 0.001, 'weight_decay': 1e-05} | 2,657 | 0.4601 ± 0.0024 | 0.8411 | 15 |
| MLP-A dropout=0.0, {'lr': 0.001, 'weight_decay': 0.0001} | 2,657 | 0.4625 ± 0.0014 | 0.8420 | 20 |
| MLP-A dropout=0.0, {'lr': 0.003, 'weight_decay': 0.0} | 2,657 | 0.4607 ± 0.0017 | 0.8414 | 9 |
| MLP-A dropout=0.0, {'lr': 0.003, 'weight_decay': 1e-05} | 2,657 | 0.4614 ± 0.0014 | 0.8412 | 8 |
| MLP-A dropout=0.0, {'lr': 0.003, 'weight_decay': 0.0001} | 2,657 | 0.4618 ± 0.0023 | 0.8414 | 12 |

Selected: (((32,), 0.0), {'lr': 0.001, 'weight_decay': 0.0001})

## Tuning MLP-B (3 seeds)

| Configuration | Parameters | Val PR-AUC | Val ROC-AUC | Best epoch |
|---|---|---|---|---|
| MLP-B dropout=0.1, {'lr': 0.0003} | 7,361 | 0.4635 ± 0.0003 | 0.8424 | 29 |
| MLP-B dropout=0.3, {'lr': 0.0003} | 7,361 | 0.4615 ± 0.0017 | 0.8420 | 34 |
| MLP-B dropout=0.5, {'lr': 0.0003} | 7,361 | 0.4583 ± 0.0009 | 0.8414 | 39 |
| MLP-B dropout=0.1, {'lr': 0.001} | 7,361 | 0.4637 ± 0.0014 | 0.8419 | 14 |
| MLP-B dropout=0.3, {'lr': 0.001} | 7,361 | 0.4613 ± 0.0006 | 0.8419 | 13 |
| MLP-B dropout=0.5, {'lr': 0.001} | 7,361 | 0.4581 ± 0.0003 | 0.8411 | 16 |
| MLP-B dropout=0.1, {'lr': 0.003} | 7,361 | 0.4642 ± 0.0012 | 0.8419 | 8 |
| MLP-B dropout=0.3, {'lr': 0.003} | 7,361 | 0.4606 ± 0.0013 | 0.8413 | 11 |
| MLP-B dropout=0.5, {'lr': 0.003} | 7,361 | 0.4573 ± 0.0026 | 0.8408 | 16 |

Selected: (((64, 32), 0.1), {'lr': 0.003})

## Test, random split (5 seeds)

| Model | PR-AUC | ROC-AUC | Seed-ensemble PR-AUC |
|---|---|---|---|
| MLP-A proposed | 0.4493 ± 0.0018 | 0.8479 | 0.4521 |
| MLP-B proposed | 0.4504 ± 0.0010 | 0.8480 | 0.4526 |
| MLP-A tuned | 0.4499 ± 0.0009 | 0.8482 | 0.4521 |
| MLP-B tuned | 0.4519 ± 0.0033 | 0.8473 | 0.4557 |
| Linear | 0.4168 ± 0.0011 | 0.8366 | 0.4169 |
| Random Forest | 0.4446 | 0.8426 | - |

Paired bootstrap, PR-AUC difference (MLPs: 5-seed ensembles):

| Comparison | Difference | 95% CI |
|---|---|---|
| MLP-B proposed − MLP-A proposed | +0.0005 | [-0.0025, +0.0036] |
| MLP-B tuned − MLP-A tuned | +0.0036 | [+0.0007, +0.0070] |
| MLP-B tuned − MLP-B proposed | +0.0031 | [+0.0011, +0.0054] |
| MLP-B tuned − Random Forest | +0.0110 | [+0.0043, +0.0187] |
| MLP-A proposed − Linear | +0.0351 | [+0.0265, +0.0433] |

## Test, chrono split (5 seeds)

| Model | PR-AUC | ROC-AUC | Seed-ensemble PR-AUC |
|---|---|---|---|
| MLP-A proposed | 0.3737 ± 0.0017 | 0.8268 | 0.3756 |
| MLP-B proposed | 0.3720 ± 0.0008 | 0.8275 | 0.3738 |
| MLP-A tuned | 0.3740 ± 0.0022 | 0.8270 | 0.3757 |
| MLP-B tuned | 0.3722 ± 0.0018 | 0.8264 | 0.3763 |
| Linear | 0.3500 ± 0.0014 | 0.8170 | 0.3501 |
| Random Forest | 0.3723 | 0.8221 | - |

Paired bootstrap, PR-AUC difference (MLPs: 5-seed ensembles):

| Comparison | Difference | 95% CI |
|---|---|---|
| MLP-B proposed − MLP-A proposed | -0.0018 | [-0.0043, +0.0009] |
| MLP-B tuned − MLP-A tuned | +0.0006 | [-0.0024, +0.0036] |
| MLP-B tuned − MLP-B proposed | +0.0025 | [+0.0005, +0.0044] |
| MLP-B tuned − Random Forest | +0.0040 | [-0.0016, +0.0099] |
| MLP-A proposed − Linear | +0.0255 | [+0.0194, +0.0321] |
