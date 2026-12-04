# Final results (2026-12-04)

- **Our model:** pretrained MobileNetV3, fine-tuned. Run `runs/20261204-090639_stage_a_final_split`.
- **Baseline:** a tiny CNN trained from scratch, about 98,000 parameters. It used the same training images, the same settings and the same test images. Run `runs/20261204-093924_baseline_tiny_cnn_tinycnn`.

The data is split 70% train / 15% validation / 15% test. The test slice was locked away: neither model trained on it, and validation (not test) picked each model's best epoch. Our own phone photos were never trained on.

## Headline numbers

The confidence threshold is off here (top answer only).

| Test set | Images | Baseline | **Ours** |
|---|---|---|---|
| Public test slice | 11,922 | 68.7% | **98.9%** (reward 99.3% of max) |
| Cluttered test (drawings on real photos) | 2,000 | 58.0% | **99.2%** |
| Our phone photos, one shape each | 29 | 41.4% | **100%** |
| Our phone photos, two overlapping shapes | 14 | 35.7% | 50.0% |
| Never-seen shapes (hearts, letter A) | 8 | 25.0% | 25.0% |

## What each chart shows

| File | What it shows | How to read it |
|---|---|---|
| `baseline_vs_ours.png` | Accuracy of both models on every test set | Each pair of bars is one test set. The red line is the 90% target. |
| `confusion_matrix_test.png` | Our model on the public test slice | Rows are the true class and columns the prediction. The diagonal counts correct answers; anything off it is a mistake, and its row and column say which classes get mixed up. |
| `confusion_matrix_test_busy.png`, `_test_own.png`, `_test_own_overlap.png`, `_test_novel_shapes.png` | The same for the other test sets | |
| `baseline_confusion_matrix_test.png` | The baseline on the public test slice | Many triangles and quadrilaterals land in the wrong column. |
| `reward_convergence.png` | Average validation reward after each epoch, using our reward matrix (+1 right shape, +0.5 unknown, 0 wrong) | It rises and then levels off: the model has converged. The line on top is the best possible reward. |
| `training_curves.png` | Loss and accuracy per epoch, training vs validation | The two curves stay close together, so the model is not overfitting (memorizing). |
| `baseline_training_curves.png` | The same for the baseline | It levels off much lower. |
| `threshold_tradeoff.png` | Precision and recall of a named shape as the confidence threshold changes | Below the threshold the app says "unknown". A higher threshold gives fewer false alarms (precision up) but more missed shapes (recall down). At the chosen 0.6, precision is 99.4% and recall 98.7%. Above about 0.9 recall collapses, because label smoothing keeps the model's confidence below about 0.95. |
| `per_class_*.csv` | Precision, recall and F1 for each class, for each test set | |
| `error_gallery_novel_shapes.png` | The never-seen shapes the model got wrong | Letter A's are called triangles and hearts ellipses, with high confidence. |
| `error_gallery_overlapping.png` | Overlapping-shape photos it got wrong | With two shapes in the box, it names one of them or says unknown. |

The error gallery for the public test set is not included, because some Open Images photos in it show people.

Charts made with `scripts/evaluate.py` and `scripts/final_charts.py`.
