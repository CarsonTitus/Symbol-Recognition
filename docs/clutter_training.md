# Teaching the model to ignore clutter (2026-11-20)

## The problem
In live phone tests the model worked on a drawn shape alone in the aiming box, but failed when anything else was in view (a hand, a desk, the card's own edges). It also called a round bottle bottom "unknown." Every training image had been one clean shape on a plain background.

## What we changed
1. **Real photos (Google Open Images).** About 8,400 square crops around single objects, labeled by outline: balls, plates, wheels, coins and doughnuts are `ellipse`; phones, tablets, TVs, monitors, picture frames, posters, whiteboards and envelopes are `quadrilateral`; plants, hands, people, pets, chairs, shoes, bottles, cars and plain scenes are `unknown_symbol`. Classes whose outline often doesn't match the label (clocks, books, windows, doors, billboards) were checked by eye and left out.
2. **Busy backgrounds** (`src/symbolcnn/busy.py`). During training, 60% of the drawings are pasted onto real scene photos, usually on a light "notecard" with its edges in view, smaller than the frame and not always centered.
3. **A cluttered check set** (`val_busy`): 500 validation drawings per class pasted onto validation photos. The model never trains on these drawings or these backgrounds.

## Results (same validation images for both models)
| | Before (drawings only) | After |
|---|---|---|
| Cluttered check set (`val_busy`, 2,000 images) | 65.3% | **99.3%** |
| Real-photo crops: ellipse (balls, plates, wheels...) | 39.0% | **93.6%** |
| Real-photo crops: quadrilateral (phones, TVs, frames...) | 25.9% | **88.1%** |
| Clean drawings (validation) | 99.4% | 99.4% |
| All validation images | 97.1% | **99.0%** |
| Phone screenshot: hand-drawn triangle on a card | triangle 88.7% | triangle 90.5% |
| Phone screenshot: round bottle bottom in a hand | unknown 81.0% | **ellipse 84.0%** |

<img src="../results/clutter/val_busy_before.png" alt="Confusion matrix before, cluttered check set" width="400"> <img src="../results/clutter/val_busy_after.png" alt="Confusion matrix after, cluttered check set" width="400">

Before, a triangle on a card in a cluttered scene was often called a quadrilateral (the card's own edges) or unknown. After, nearly every image is right.

## Honest caveats
- The cluttered check set is made **the same way** as the training clutter, so 99.3% overstates how well it will do on real phone video. The real test is the phone, and our own photos.
- Open Images has no reliable triangle-shaped objects, so real-world triangles (signs, rulers) still have to come from our own photos.
- Run: `runs/20261120-113531_stage_a_busy` (best epoch 20). Phone model: exported and checked against PyTorch (100% same answers), app rebuilt, **not yet installed on the Pixel**.
