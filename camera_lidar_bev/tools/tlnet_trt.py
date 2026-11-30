#!/usr/bin/env python3
"""TLNet traffic-light detector on TensorRT (front narrow camera), without ROS.

The model (models/tlnet/tlnet_n_all3y.onnx, see its README; tlnet_n_all3.onnx and tlnet_n_full.onnx are the earlier
ones, same input / output) takes the top 448 rows of the 1024 x 768 narrow image as
RGB 0-1 (1 x 3 x 448 x 1024) and gives 8960 candidates x (cx, cy, w, h, red, yellow, green, other), scores already
sigmoid, no NMS. Here everything after the JPEG/raw image arrives stays on the GPU: the strip is uploaded as uint8,
converted to float RGB CHW, run through the FP16 engine, thresholded and NMS'd per class (torchvision), and only the
few final boxes come back. The work runs on its own CUDA stream with the lowest priority, so kernels of other
processes' higher-priority streams go first; the engine's workspace is 256 MB at most.

Build the engine once on the Thor (engines are tied to the GPU and TensorRT version):
  /usr/src/tensorrt/bin/trtexec --onnx=models/tlnet/tlnet_n_all3y.onnx --fp16 \
      --saveEngine=models/tlnet/tlnet_n_all3y_fp16.engine --memPoolSize=workspace:256

  det = TLNet('models/tlnet/tlnet_n_all3y_fp16.engine'); boxes = det(bgr_frame)   # [(x0, y0, x1, y1, class, score)]
"""
from pathlib import Path

import tensorrt as trt
import torch
import torchvision

CLASSES = ('red', 'yellow', 'green', 'other')
STRIP_H, STRIP_W = 448, 1024


class TLNet:
    def __init__(self, engine_path, conf=0.25, iou=0.6, device='cuda'):
        self.conf, self.iou, self.device = conf, iou, torch.device(device)
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'could not load {engine_path} (built for another GPU or TensorRT version?)')
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        in_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        out_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        if in_shape != (1, 3, STRIP_H, STRIP_W):
            raise RuntimeError(f'unexpected input shape {in_shape}')
        # lowest priority: in CUDA a larger number is a lower priority, and PyTorch's 0 is the lowest it offers
        self.stream = torch.cuda.Stream(device=self.device, priority=0)
        self.input = torch.empty(in_shape, dtype=torch.float32, device=self.device)
        self.output = torch.empty(out_shape, dtype=torch.float32, device=self.device)
        self.context.set_tensor_address(self.input_name, self.input.data_ptr())
        self.context.set_tensor_address(self.output_name, self.output.data_ptr())
        self.strip = torch.empty((STRIP_H, STRIP_W, 3), dtype=torch.uint8, device=self.device)
        self.host = torch.empty((STRIP_H, STRIP_W, 3), dtype=torch.uint8).pin_memory()

    def raw(self, frame, bgr=True):
        """The engine's raw output (8 x 8960 numpy), for comparisons with the ONNX model."""
        self(frame, bgr)
        return self.output[0].cpu().numpy()

    def __call__(self, frame, bgr=True):
        """frame: H x W x 3 uint8 (numpy), at least 448 x 1024, the 1024 x 768 narrow image -> final boxes."""
        if frame.shape[0] < STRIP_H or frame.shape[1] < STRIP_W:
            raise ValueError(f'frame {frame.shape} is smaller than the {STRIP_W} x {STRIP_H} strip')
        self.host.numpy()[:] = frame[:STRIP_H, :STRIP_W]
        with torch.cuda.stream(self.stream):
            self.strip.copy_(self.host, non_blocking=True)
            x = self.strip.permute(2, 0, 1).float().div_(255.0)
            if bgr:
                x = x.flip(0)  # BGR -> RGB
            self.input[0].copy_(x)
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError('TensorRT execution failed')
            p = self.output[0].T  # 8960 x 8
            scores, cls = p[:, 4:].max(1)
            keep = scores >= self.conf
            p, scores, cls = p[keep], scores[keep], cls[keep]
            boxes = torch.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
            idx = torchvision.ops.batched_nms(boxes, scores, cls, self.iou)
            out = torch.cat([boxes[idx], cls[idx, None].float(), scores[idx, None]], 1).cpu()
        self.stream.synchronize()
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), CLASSES[int(b[4])], float(b[5])) for b in out.numpy()]


def default_engine():
    return Path(__file__).resolve().parents[2] / 'models/tlnet/tlnet_n_all3y_fp16.engine'  # all3, full: earlier models


if __name__ == '__main__':
    import sys
    import time

    import cv2
    det = TLNet(sys.argv[2] if len(sys.argv) > 2 else default_engine())
    img = cv2.imread(sys.argv[1])
    for _ in range(20):
        det(img)
    t0 = time.perf_counter()
    for _ in range(200):
        boxes = det(img)
    print(f'{(time.perf_counter() - t0) / 200 * 1000:.2f} ms per frame (upload + engine + NMS + download)')
    for b in boxes:
        print('%-6s %.2f  box %.0f %.0f %.0f %.0f' % (b[4], b[5], *b[:4]))
