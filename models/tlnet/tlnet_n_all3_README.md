# TLNet-n traffic-light detector (`tlnet_n_all3.onnx`)

A small detector for the **front narrow camera**. It finds traffic lights and gives the state of each one: **red,
yellow, green or other**. It is meant to run on the Jetson Thor through TensorRT.

This model replaces `tlnet_n_full.onnx`. It has the same network, input and output, so it is a drop-in swap. The only
difference is that it was trained on two more drives, recorded on an overcast afternoon.

| | |
|---|---|
| File | `tlnet_n_all3.onnx` (3.4 MB, ONNX opset 17, FP32) |
| SHA-256 | `25a0d1fe146efa5f6e078e8eb45c4a720aedffe41ed928aaa7ff5ebfc34e0bf1` |
| Network | TLNet scale n (`code/tlnet.yaml`): YOLO11 blocks, detection heads at stride 8 and 16 only, 788 k parameters, 4.9 GFLOPs |
| Trained from | `results/tlnet_n_all3/weights/best.pt` (epoch 150 of 150), exported 2026-11-29 with Ultralytics 8.3.81 |
| Training data | three recordings, every light labelled by hand, 6044 training strips in all (see below) |

| Recording | Conditions | Used for |
|---|---|---|
| `20261126_102933` (~10 min) | sunny morning | 5549 train, 637 val, 671 test strips (6 s time blocks) |
| `20261128_160612` | overcast afternoon | 198 train strips, all of it |
| `20261128_160831` | overcast afternoon, 2 min after the one above | 297 train strips, all of it |

## Input

| Name | Shape | Type |
|---|---|---|
| `images` | `1 x 3 x 448 x 1024` (N, C, H, W) | float32 |

- Take the **top 448 rows** of the 1024 x 768 front-narrow frame (rows 0–447, all 1024 columns).
  Do not resize or letterbox it: the strip is exactly the network size.
- Channel order is **RGB**. Swap channels if your decoder gives BGR, as OpenCV does.
- Scale pixels to **0–1** by dividing by 255. Do not subtract a mean or divide by a standard deviation.
- Convert HWC to CHW and add the batch dimension. The batch size is fixed at 1.

Lights in the lower 320 rows of the frame are never seen. This is fine for this camera, where lights sit
in the top part of the image.

## Output

| Name | Shape | Type |
|---|---|---|
| `output0` | `1 x 8 x 8960` | float32 |

There are 8960 candidate boxes: 56 x 128 = 7168 at stride 8, plus 28 x 64 = 1792 at stride 16.
For each candidate, the 8 values are:

| Row | Meaning |
|---|---|
| 0–3 | box as **centre x, centre y, width, height**, in pixels of the 1024 x 448 strip. These are the same as full-frame pixels, because the strip starts at row 0. |
| 4 | score **red**: a vehicle signal facing the car, red lit |
| 5 | score **yellow**: yellow / amber lit |
| 6 | score **green**: green lit |
| 7 | score **other**: a signal with no lamp lit, seen from the back or side, or a pedestrian signal |

The scores have already been through a sigmoid (0–1), and they are independent per class, not a softmax.

**The model does not include NMS.** The caller must:
1. take the highest class score of each candidate;
2. drop candidates below the confidence threshold. 0.25 is the value the test numbers below use;
3. run non-maximum suppression per class (IoU 0.6 was used here).

## Example (Python, tested)

This code was checked against the Ultralytics PyTorch predictor on 8 test frames. It gave the same 28 boxes, with the
same classes, and no box corner differed by more than 0.5 px. On the car, replace `cv2.dnn` with TensorRT and keep the
same pre- and post-processing.

```python
import cv2
import numpy as np

CLASSES = ['red', 'yellow', 'green', 'other']


def preprocess(bgr_full):
    """1024 x 768 BGR front-narrow frame -> 1 x 3 x 448 x 1024 float32 tensor."""
    strip = bgr_full[:448, :1024]                      # top strip, no resize, no padding
    x = strip[:, :, ::-1].astype(np.float32) / 255.0   # BGR -> RGB, 0..1
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # HWC -> 1 x C x H x W


def postprocess(out, conf_thres=0.25, iou_thres=0.6):
    """out: 1 x 8 x 8960 -> list of (x0, y0, x1, y1, class_name, score) in pixels of the 1024 x 768 frame."""
    p = out[0].T                                       # 8960 x 8
    scores = p[:, 4:]                                  # already sigmoid, 0..1
    cls = scores.argmax(1)
    conf = scores.max(1)
    keep = conf >= conf_thres
    p, cls, conf = p[keep], cls[keep], conf[keep]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    out_boxes = []
    for c in np.unique(cls):                           # NMS per class
        idx = np.where(cls == c)[0]
        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes[idx]]
        for j in np.array(cv2.dnn.NMSBoxes(xywh, conf[idx].tolist(), conf_thres, iou_thres)).reshape(-1):
            i = idx[j]
            out_boxes.append((*boxes[i].tolist(), CLASSES[c], float(conf[i])))
    return sorted(out_boxes, key=lambda b: -b[5])


if __name__ == '__main__':
    import sys
    net = cv2.dnn.readNetFromONNX(sys.argv[1])         # or onnxruntime / TensorRT
    frame = cv2.imread(sys.argv[2])
    net.setInput(preprocess(frame))
    for b in postprocess(net.forward()):
        print('%-6s %.2f  box %.0f %.0f %.0f %.0f' % (b[4], b[5], *b[:4]))
```

Save it as `decode_example.py` and run it with `python decode_example.py tlnet_n_all3.onnx frame.jpg`.

## Building the TensorRT engine (on the Thor)

An engine only runs on the GPU and TensorRT version it was built with, so build it on the Thor itself:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=tlnet_n_all3.onnx --fp16 --saveEngine=tlnet_n_all3_fp16.engine --memPoolSize=workspace:256
```

**Not yet checked on the Thor:** the FP16 engine's speed and its accuracy against these FP32 numbers. Before relying
on it, run the engine on a few recorded frames and compare its boxes with the ONNX model's.

## Accuracy

### Test split of the sunny drive (never trained on)

This is the same test set as for `tlnet_n_full`, so the two models can be compared directly. It is 671 strips, taken
from every 6 s block whose index is 4 mod 10 (`build_dataset.py --chunk-s 6`), with 2739 labelled boxes. Box matches
need IoU 0.5.

| Class | Boxes | mAP50 `tlnet_n_all3` | mAP50 `tlnet_n_full` |
|---|---|---|---|
| all | 2739 | **0.943** | 0.947 |
| red | 1149 | **0.980** | 0.975 |
| green | 529 | 0.928 | 0.934 |
| other | 1061 | 0.920 | 0.931 |
| yellow | 0 | not measured | not measured |

The new model's mAP50-95 is 0.801, its precision 0.917 and its recall 0.908. On this drive the two models are equal
within noise. Adding the overcast drives did not cost anything here.

**What happens to each labelled light** (confidence 0.25):

| True class | Correct | Called red | Called green | Called other | Missed |
|---|---|---|---|---|---|
| red (1149) | 1035 | n/a | 3 | 0 | 111 |
| green (529) | 469 | 2 | n/a | 1 | 57 |
| other (1061) | 922 | 0 | 10 | n/a | 129 |

**The red/green mix-ups have been checked by eye:**
- The 3 "red called green" are frames 009726 and 009728 of track 1388. They are **labelling errors, not model
  errors**: the lit lamp is the second lamp of a four-lamp left-turn head, a **yellow arrow**, but it was labelled red.
  The model's "green" is still wrong. It has seen few yellow lights (see Limits).
- The 2 "green called red" (frames 008030–008056) are a small sideways head about 20 px tall. The green lamp is lit,
  and the red guess has a low score (0.29–0.44). The old model made the same mistake once on this head.

**Recall by box height** (in pixels in the image, confidence 0.25, IoU 0.5):

| Height | < 12 px | 12–16 | 16–20 | 20–30 | > 30 |
|---|---|---|---|---|---|
| red | 223 / 326 | 90 / 97 | (none) | (none) | 726 / 726 |
| green | 40 / 61 | 42 / 58 | 34 / 45 | 56 / 61 | 304 / 304 |
| other | 53 / 88 | 263 / 287 | 101 / 113 | 218 / 223 | 336 / 350 |

Compared with `tlnet_n_full`, the 12–30 px "other" lights improved most, from 418 / 623 to 582 / 623 found.

### Overcast drives (trained on, so not a fair test)

These numbers show that the new drives were learned. **They do not show how the model does on a new overcast day.**

| True red lights (823) | `tlnet_n_full` (never saw these drives) | `tlnet_n_all3` (trained on them) |
|---|---|---|
| Called red | 180 (22 %) | 789 (96 %) |
| Called green | 18 | 2 |
| Called other | 223 | 1 |
| Missed | 402 | 31 |

The old model failed here because the red lamps on this overcast day look pale salmon against a bright sky. It called
the near ones "other" and missed the distant ones (about 12 px). The new model's recall by height on these drives is
90 % (red) and 72 % (other) below 12 px. Above 12 px it is 97–100 % for red, 89 % for other at 12–16 px, and
98–100 % for everything larger.

## Limits

- **No independent test of overcast light yet.** Both overcast recordings are in training and were taken 2 minutes
  apart. The next drive on a different day should be kept as a test-only drive (`build_dataset.py --split test`).
- **Yellow is untested and weak.** Only 169 training boxes, all from the sunny drive, and none in the overcast drives.
  At least one yellow arrow (track 1388, end of the track) is labelled red, so the true count is a little higher and
  some "red" training boxes are really yellow. Do not rely on the yellow class.
- **Distant lights are often missed.** Below about 12 px tall, only 60–70 % are found on the sunny drive.
  Use a tracker, or require detections in several frames, before acting on a far light.
- **Rare red/green mix-ups still happen** (2 of 1678 red and green lights on the sunny test set, both at low score).
  Use temporal smoothing, and do not act on a single frame's colour.
- **Three drives, daytime, one camera.** Night, rain, low sun, other cities and other signal designs are untested,
  and so is a different exposure or white balance setting. The red lamps clip towards yellow-white on this camera.
- **The labels have known gaps.**
  - About 90 % of the second half of the sunny drive was labelled by accepting the earlier model's pre-filled guesses.
  - About 40 signal heads that no tracker found were never labelled. They count as background, which can push
    "other" down a little.
  - On the overcast drives, two red-to-green changes are labelled 1–2 frames late (tracks #36 and #106).
- **Class "other" combines three kinds of light:** signals with no lamp lit, signals seen from the back or side, and
  pedestrian signals. Treat "other" as "a traffic light, but not a red, yellow or green one facing the car".

## Licence note

The network was built and trained with Ultralytics (AGPL-3.0), and its YOLO11n start weights also come from
Ultralytics, which is why the ONNX metadata names that licence. Check whether this affects how you can deploy the model.

## Reproducing

```bash
python3 code/build_dataset.py --dataset data/labels/20261126_102933 --recording /home/adas/Desktop/20261126_102933 --chunk-s 6
```

```bash
python3 code/build_dataset.py --dataset data/labels/20261128_160612 --recording /home/adas/Desktop/ImageNetTraining/20261128_160612 --split train
```

```bash
python3 code/build_dataset.py --dataset data/labels/20261128_160831 --recording /home/adas/Desktop/ImageNetTraining/20261128_160831 --split train
```

```bash
python3 code/combine_datasets.py --out data/combined/all3 data/labels/20261126_102933 data/labels/20261128_160612 data/labels/20261128_160831
```

```bash
YOLO_AUTOINSTALL=false YOLO_OFFLINE=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 code/train.py --data data/combined/all3/data.yaml --scale n --batch 16 --name tlnet_n_all3
```

```bash
python3 code/export_onnx.py --weights results/tlnet_n_all3/weights/best.pt
```

Training ran 150 epochs at 1024 px with batch 16 on an RTX 4080 SUPER, and took about 2 h.
Augmentation:
- hue shift off, so the colours stay true;
- saturation ±0.4 and brightness ±0.35;
- scale 0.6–1.4x;
- horizontal flip on;
- mosaic on, switched off for the last 15 epochs.
