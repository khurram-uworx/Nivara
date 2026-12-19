"""Generate committed Torch reference logits for the vision CPU/Silk parity gates (#1860).

Runs the real HuggingFace safetensors checkpoints through the reference PyTorch
architectures on the shared, committed samples/data/compare_input.bin and writes
raw F32 little-endian logits into samples/data/torch-comparison/. Prints the
provenance (checkpoint/input/output SHA256, Torch version, thread count) so the
committed fixtures can be regenerated and audited.
"""

import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from hf_loader import MODELS_DIR, load_safetensors
from mobilenet import MobileNetV2HF, load_weights as load_mobilenet_weights
from resnet18 import ResNet18HF, load_weights as load_resnet_weights

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
TORCH_DIR = os.path.join(REPO_ROOT, "samples", "data", "torch-comparison")
INPUT_PATH = os.path.join(REPO_ROOT, "samples", "data", "compare_input.bin")

MODELS = (
    ("mobilenet_v2", 1001, MobileNetV2HF, load_mobilenet_weights,
     "vision_mobilenet_v2_logits.bin"),
    ("resnet18", 1000, ResNet18HF, load_resnet_weights,
     "vision_resnet18_logits.bin"),
)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    torch.set_num_threads(1)
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} "
          f"numpy={np.__version__}")

    inp_np = np.fromfile(INPUT_PATH, dtype=np.float32).reshape(1, 3, 224, 224)
    inp = torch.from_numpy(inp_np)
    print(f"input={INPUT_PATH} sha256={sha256(INPUT_PATH)} shape={list(inp.shape)}")

    os.makedirs(TORCH_DIR, exist_ok=True)
    for name, num_classes, model_cls, load_weights, out_name in MODELS:
        model_dir = os.path.join(MODELS_DIR, name)
        ckpt = os.path.join(model_dir, "model.safetensors")
        tensors = load_safetensors(model_dir)
        model = model_cls(num_classes=num_classes)
        model.eval()
        load_weights(model, tensors)
        with torch.no_grad():
            logits = model(inp)
        out_path = os.path.join(TORCH_DIR, out_name)
        logits.numpy().astype(np.float32).tofile(out_path)
        top = torch.topk(logits[0], 1)
        print(f"{name}: checkpoint={ckpt} sha256={sha256(ckpt)} "
              f"logits={list(logits.shape)} argmax={int(top.indices[0])} "
              f"output={out_path} sha256={sha256(out_path)}")


if __name__ == "__main__":
    main()
