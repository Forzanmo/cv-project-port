"""Export the existing trained head and frozen backbone; verify logits numerically."""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from flower_demo import backbone, CLASSES

def export(source: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(source / "flower_head.npz", allow_pickle=False) as f:
        coef, intercept, classes = f["coef"], f["intercept"], f["classes"]
    assert coef.shape == (20, 1280) and intercept.shape == (20,)
    assert np.array_equal(classes, np.arange(20))
    assert np.isfinite(coef).all() and np.isfinite(intercept).all()
    manifest = json.loads((source / "flower_manifest.json").read_text())
    assert manifest["labels"] == list(CLASSES)
    head = nn.Linear(1280, 20)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(coef))
        head.bias.copy_(torch.from_numpy(intercept))
    model = nn.Sequential(backbone(), head).eval()
    target = dest / "flower.onnx"
    torch.manual_seed(0)
    example = torch.randn(1, 3, 128, 128)
    torch.onnx.export(model, example, str(target), opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamo=False, external_data=False)
    onnx.checker.check_model(str(target))
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for image in (example, torch.zeros_like(example), torch.ones_like(example)):
            native = model(image).numpy()
            expected = backbone()(image).numpy() @ coef.T + intercept
            actual = session.run(["logits"], {"image": image.numpy()})[0]
            np.testing.assert_allclose(actual, native, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    manifest["export"] = {"format": "ONNX", "opset": 17, "logit_parity": "passed; three deterministic tensors"}
    (dest / "flower_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("outputs/flower-demo"))
    parser.add_argument("--dest", type=Path, default=Path("outputs/static-publish/model"))
    args = parser.parse_args()
    export(args.source, args.dest)
