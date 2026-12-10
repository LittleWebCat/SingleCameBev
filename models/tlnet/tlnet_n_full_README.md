# TLNet-n traffic-light detector (`tlnet_n_full.onnx`)

A small detector for the **front narrow camera**. It finds traffic lights and gives the state of each one: **red,
yellow, green or other**. It is meant to run on the Jetson Thor through TensorRT.

| | |
|---|---|
| File | `tlnet_n_full.onnx` (3.4 MB, ONNX opset 17, FP32) |
| SHA-256 | `4f267070e98851103d7e319370ccf4ee72efa498c1e3957ffedc0c8150f4f015` |
| Network | TLNet scale n (`code/tlnet.yaml`): YOLO11 blocks, detection heads at stride 8 and 16 only, 788 k parameters, 4.9 GFLOPs |
| Trained from | `results/tlnet_n_full/weights/best.pt` (epoch 114 of 150), exported 2026-11-28 with Ultralytics 8.3.81 |
| Training data | recording `20261126_102933` (one ~10 min daytime drive), every light labelled by hand |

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

This code was checked against the Ultralytics PyTorch predictor on 8 test frames: it gave the same 42 boxes, with the
same classes, to within 0.01 px. On the car, replace `cv2.dnn` with TensorRT and keep the same pre- and post-processing.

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

Save it as `decode_example.py` and run it with `python decode_example.py tlnet_n_full.onnx frame.jpg`.

## Building the TensorRT engine (on the Thor)

An engine only runs on the GPU and TensorRT version it was built with, so build it on the Thor itself:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=tlnet_n_full.onnx --fp16 --saveEngine=tlnet_n_full_fp16.engine --memPoolSize=workspace:256
```

**Not yet checked on the Thor:** the FP16 engine's speed and its accuracy against these FP32 numbers. Before relying
on it, run the engine on a few recorded frames and compare its boxes with the ONNX model's.

## Accuracy

Measured on the held-out test split of the same drive. That split is 671 strips, taken from every 6 s block whose index
is 4 mod 10 (`build_dataset.py --chunk-s 6`); val is a separate 637 strips. There are 2739 labelled boxes, scored at
confidence 0.25 and IoU 0.5.

| Class | Boxes | mAP50 | Notes |
|---|---|---|---|
| all | 2739 | **0.947** | mAP50-95 0.822, precision 0.945, recall 0.903 |
| red | 1149 | 0.975 | |
| green | 529 | 0.934 | |
| other | 1061 | 0.931 | the weakest class |
| yellow | 0 | not measured | only 169 training boxes, from three moments of the drive |

**Confusions:**
- Red and green were never mistaken for each other or for other.
- 10 "other" lights were called green, and 1 green was called other.
- Most errors are lights the model missed: 121 red, 52 green and 194 other.

**Recall by box height** (in pixels in the image):

| Height | < 12 px | 12–16 | 16–20 | 20–30 | > 30 |
|---|---|---|---|---|---|
| red | 220 / 326 | 87 / 97 | (none) | (none) | 726 / 726 |
| green | 41 / 61 | 44 / 58 | 38 / 45 | 56 / 61 | 304 / 304 |
| other | 53 / 88 | 172 / 287 | 60 / 113 | 186 / 223 | 343 / 350 |

For comparison, the first model (`tlnet_n_part1`), trained on the first 4.5 minutes only, scored mAP50 0.866 on this
same test set.

## Limits

- **Yellow is untested.** Do not rely on the yellow class until it has been trained and tested on more data.
- **Distant lights are often missed.** Below about 12 px tall, only 50–70 % are found.
  Use a tracker, or require detections in several frames, before acting on a far light.
- **The data is one drive, in daytime, on one camera.** Night, rain, low sun, other cities and other signal designs
  are untested, and so is a different exposure or white balance setting. The red lamps clip towards yellow-white on this camera.
- **The test set comes from the same drive as the training data,** so the numbers above are probably better than the
  model will do on a new route.
- **The labels have known gaps.**
  - About 90 % of the second half of the drive was labelled by accepting the earlier model's pre-filled guesses.
  - About 40 signal heads that no tracker found were never labelled (the model lights left unreviewed in the label
    tool's Missed lights mode). They count as background, which can push "other" down a little.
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
YOLO_AUTOINSTALL=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 code/train.py --scale n --batch 16 --name tlnet_n_full
```

```bash
python3 code/export_onnx.py --weights results/tlnet_n_full/weights/best.pt
```

Training ran 150 epochs at 1024 px with batch 16 on an RTX 4080 SUPER, and took about 1 h 50 min.
Augmentation:
- hue shift off, so the colours stay true;
- saturation ±0.4 and brightness ±0.35;
- scale 0.6–1.4x;
- horizontal flip on;
- mosaic on, switched off for the last 15 epochs.
