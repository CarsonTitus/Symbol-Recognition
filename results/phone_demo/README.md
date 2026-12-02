# Phone demo: an off-the-shelf detector (YOLO) vs our CNN

Screenshots from a Pixel 9 Pro XL, 2026-12-02.

- **YOLO:** the Ultralytics YOLO app running YOLO26n, a general object detector trained on
  80 everyday object types (keyboard, mouse, person, book...). Recorded in landscape.
- **Our CNN:** our Android app (`android/`) with the model
  `runs/20261202-101416_stage_a_signs_v2` (trained with drawings, real-object photos, busy
  backgrounds and traffic signs). It names the outline of the main thing in the aiming box.

**The point:** YOLO finds the objects it was trained on, but it has no "triangle" category, so it
never sees a shape drawn on a card. It even calls the notepad a "book". Our classifier names the
drawn shape, and also the outline of real objects. In a full system the two work together: a
detector finds *where* a mark is (Step 1), and our CNN names it (Step 2).

## Slide images

| File | Shows |
|---|---|
| `slide_yolo_vs_cnn.jpg` | YOLO finds the keyboard but no drawn triangle, and calls the notepad a "book"; our CNN: TRIANGLE 90%, real box QUADRILATERAL 89% |
| `slide_cnn_real_world.jpg` | Bottle bottom ELLIPSE 89%, monitor QUADRILATERAL 92%, triangle on a cluttered desk TRIANGLE 84%, watch with screen on UNKNOWN |
| `slide_watch_on_off.jpg` | Same watch: screen on is UNKNOWN (the busy display hides the outline), screen off is ELLIPSE 87% |

## YOLO

| File | Result |
|---|---|
| `yolo_monitor_keyboard.jpg` | At the monitor: finds the keyboard |
| `yolo_keyboard_mouse.jpg` | Keyboard 90%, mouse 85% |
| `yolo_keyboard_found_triangle_missed.jpg` | Keyboard found; the drawn triangle card (lower right) gets no box |
| `yolo_notepad_book_triangle_missed.jpg` | The notepad is called a "book" (66%); the triangle on it is not seen |

## Our CNN: correct

| File | Result |
|---|---|
| `cnn_drawn_triangle.jpg` | Drawn triangle: TRIANGLE 90% |
| `cnn_box_quadrilateral.jpg` | Box, with a hand partly over it: QUADRILATERAL 89% |
| `cnn_bottle_bottom_ellipse.jpg` | Bottle bottom: ELLIPSE 89% |
| `cnn_bottle_top_ellipse.jpg` | Bottle top: ELLIPSE 86% |
| `cnn_monitor_quadrilateral.jpg` | Monitor: QUADRILATERAL 92% |
| `cnn_cluttered_triangle_1.jpg`, `_2.jpg` | Triangle card among a mouse, earbuds case, bottle and box: TRIANGLE 83% and 84% |
| `cnn_watch_off_ellipse.jpg` | Watch, screen off: ELLIPSE 87% |
| `cnn_watch_on_unknown.jpg` | Watch, screen on: UNKNOWN |
| `cnn_bottle_side_unknown.jpg` | Side of a bottle held in a hand: UNKNOWN (not a clean outline) |

## Our CNN: mistakes (for the failure discussion)

| File | Result |
|---|---|
| `miss_triangle_and_circle.jpg` | A triangle and a circle in one box: ELLIPSE 50% (unsure) |
| `miss_diamond_and_circle.jpg` | A diamond and a circle in one box: ELLIPSE 75% |

The model was trained on one main shape per image, so with two shapes in the box it has to guess
which one counts. In a full system, Step 1 would draw a separate box around each mark.
