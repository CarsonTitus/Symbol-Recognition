# Traffic signs: real-world triangles (2026-12-02)

## Why

Until now the model learned "triangle" almost only from drawings. Open Images (our real-object
photos) has no reliable triangle-shaped objects. So we added real photos of traffic signs from
GTSRB, the German Traffic Sign Recognition Benchmark (credit in `data/SOURCES.md`):

| Sign type | Our class | Photos used |
|---|---|---|
| Warning signs and yield (red-bordered triangles) | `triangle` | 1,104 |
| Round signs (speed limits, no entry, blue direction signs) | `ellipse` | 1,500 |
| "Priority road" (yellow diamond) | `quadrilateral` | 207 |
| Stop sign (octagon) | not used | 0 |

Each sign was filmed as about 30 nearly identical video frames (a "track"). We keep only the 3
largest frames per track, and every frame of a track stays in the same split, so validation
always shows the model signs it has never seen.

## Results (same validation images for both models)

| Validation images | Before (clutter model) | After (with signs) |
|---|---|---|
| **Traffic-sign triangles** (165) | 46.7% | **99.4%** |
| Traffic-sign round signs (225) | 98.2% | 100% |
| Traffic-sign diamonds (30) | 86.7% | 100% |
| Open Images ellipse / quadrilateral / unknown | 93.6% / 88.1% / 97.8% | 95.3% / 88.1% / 96.5% |
| Drawings (all four classes, 10,340) | 99.3% | 99.4% |
| Cluttered drawings (`val_busy`, 2,000) | 99.3% | 99.4% |
| **All validation** | 98.2% | **99.0%** |

Before, the model called half the real triangle signs a quadrilateral or unknown. Now it names
them. Drawings did not get worse.

**Caution:** all signs are German and come from one dataset, so validation signs look a lot like
training signs. US yield and warning signs (yellow diamonds are quadrilaterals!) and our own
photos are the real test.

Run: `runs/20261202-101416_stage_a_signs_v2` (best epoch 19). Exported to the phone app.

## A split bug we found

The first try put almost every sign into training and only 59 (all round) into validation.
Groups are placed biggest first, and a 3-frame sign track was bigger than most other groups, so
they all filled training before validation got any. Signs are now split one shape at a time
(`scripts/prepare_data.py`), giving each shape about 15% in validation.
