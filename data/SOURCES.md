# Data sources and licenses

Every dataset we use, where it came from, and its license (CLAUDE.md §5a).
**Rule:** check a dataset's license before using it, and record it here. Mark "verified" only after reading the license yourself.

| Dataset | Link | License | Verified? | Used for |
|---|---|---|---|---|
| Hand-Drawn Shapes (HDS) | https://github.com/frobertpixto/hand-drawn-shapes-dataset | CC BY 4.0 (Creative Commons Attribution: free to use with credit) | Yes: dataset README, 2026-11-18 | `triangle` ← triangle; `quadrilateral` ← rectangle; `ellipse` ← ellipse ("other" not used: it mixes hearts and letters, held back as never-seen shapes) |
| Quick, Draw! (Google) | https://github.com/googlecreativelab/quickdraw-dataset | CC BY 4.0 | Yes: dataset README, 2026-11-18 | `triangle` ← triangle; `quadrilateral` ← square; `ellipse` ← circle; `unknown_symbol` ← star, hexagon, zigzag, squiggle, line. **diamond not used**: ~1 in 4 is drawn as an upside-down triangle (gem shape). Octagon and smiley face (ellipse-like outlines) and lightning (held back) downloaded but not used |
| Geometric Shapes (text background) | https://huggingface.co/datasets/0-ma/geometric-shapes | MIT | Yes: dataset card, 2026-11-18 | `unknown_symbol` ← label "1" (text, no shape: blank-background examples) |
| Geometric Shapes Mathematics | https://www.kaggle.com/datasets/reevald/geometric-shapes-mathematics | CC0 1.0 (public domain: no restrictions, credit optional) | Yes: Kaggle dataset metadata, 2026-11-18 | `triangle` ← triangle; `quadrilateral` ← square, rectangle, rhombus, parallelogram, trapezoid, kite; `ellipse` ← circle. Note: computer-generated "hand-drawn style" outlines, not drawn by people |
| Four Shapes | https://www.kaggle.com/datasets/smeschke/four-shapes | CC0 1.0 (public domain) | Yes: Kaggle dataset metadata, 2026-11-18 | `triangle` ← triangle; `quadrilateral` ← square; `ellipse` ← circle; `unknown_symbol` ← star. Filled black silhouettes cut from one video per shape (one physical cut-out each), so only every 12th frame is used |
| Open Images (Google), validation + test subsets | https://storage.googleapis.com/openimages/web/index.html | Annotations: CC BY 4.0 (Google LLC). Images: **listed** as CC BY 2.0, each with its own Flickr author; Google makes no guarantee about each image's license | Yes: Open Images "Licenses" section, 2026-11-20. Only images listed as CC BY 2.0 are downloaded, and every image's author and page are saved in `data/raw_public/open_images/attribution.csv` | Real photos. Object crops: `ellipse` ← balls, plates, wheels, coins, doughnuts; `quadrilateral` ← phones, tablets, TVs, monitors, picture frames, posters, whiteboards, envelopes; `unknown_symbol` ← plants, flowers, trees, hands, people, dogs, cats, chairs, shoes, bottles, cars, and crops of plain scenes. Whole scene photos are also used as **busy backgrounds** behind the drawings (`data.busy_background`) |
| Our own photos | taken by the team on a Pixel 9 Pro XL (plus iPhone photos for training) | Ours; every photographed person/drawer agreed | n/a | all four classes; the **only** source for `test/` |

## Credit lines (for the presentation and README)

- Hand-drawn Shapes (HDS) Dataset © 2022 by Francois Robert, licensed under CC BY 4.0.
- Quick, Draw! data made available by Google, Inc. under the Creative Commons Attribution 4.0 International license.
- Geometric Shapes Dataset (`0-ma/geometric-shapes`) on Hugging Face, MIT license.
- Geometric Shapes Mathematics by Moch. Galang Rivaldo (Kaggle `reevald/geometric-shapes-mathematics`), CC0 1.0.
- Four Shapes by smeschke (Kaggle `smeschke/four-shapes`), CC0 1.0.
- Open Images Dataset (Google): annotations CC BY 4.0; images by their Flickr authors under CC BY 2.0 (per-image credits in `data/raw_public/open_images/attribution.csv`).
