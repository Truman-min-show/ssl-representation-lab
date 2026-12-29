"""Offline architecture checks only. Never selects training weights or writes a lock."""
import argparse
import hashlib
from pathlib import Path


EM_REVISION = "62499afceaad5a072d77555291781b0a9d688fbd"
CHECKSUMS = {
    "slip-simclr": "c597f769357088924f8f88718c7964084e66495d0045eff1adc0b018007397c4",
    "em-simclr": "61937faf15f525fb36da0a0cceca8587c1a240fa7f216245060c70aaee6b295d",
    "em-mae": "29bbc2e1e773bc8d5a8ff866211f868210b8cc72bb97e09d3d9a60be7c2f99d5",
}


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("file does not match the recorded checkpoint")


def em_state(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)["encoder_state_dict"]
    for suffix in ("weight", "bias"):
        dst = f"patch_embed.proj.{suffix}"
        if dst in state:
            raise ValueError("ambiguous patch embedding")
        state[dst] = state.pop(f"patch_embed.proj.0.{suffix}")
    return state


def slip_state(path):
    import types
    import numpy as np
    import torch
    # The original training archive includes a namespace and an optimizer scalar.
    # Keep the restricted loader on, even for a file with the right digest.
    allowed = [types.SimpleNamespace, np.dtype, type(np.dtype("float64")),
               (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]
    with torch.serialization.safe_globals(allowed):
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if obj["args"].model != "SIMCLR_VITB16" or obj["epoch"] != 25:
        raise ValueError("wrong objective, architecture or epoch")
    prefix = "module.visual."
    return {k.removeprefix(prefix): v for k, v in obj["state_dict"].items()
            if k.startswith(prefix)}


def check(name, path):
    verify_file(path, CHECKSUMS[name])
    import timm
    import torch
    from functools import partial

    torch.set_num_threads(min(4, torch.get_num_threads()))
    em = name.startswith("em-")
    state = em_state(path) if em else slip_state(path)
    channels = 1 if em else 3
    # Match the source encoder's normalization and input shape.
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0,
                              global_pool="token", in_chans=channels,
                              norm_layer=partial(torch.nn.LayerNorm, eps=1e-5 if em else 1e-6))
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        x = torch.linspace(0, 1, channels * 224 * 224).reshape(1, channels, 224, 224)
        if not em:
            mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
            std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
            x = (x - mean) / std
        tokens = model.forward_features(x)
        cls = model(x)
        if (tokens.shape != (1, 197, 768) or cls.shape != (1, 768)
                or not torch.isfinite(tokens).all() or not torch.equal(tokens[:, 0], cls)):
            raise ValueError("non-finite, incomplete or inconsistent features")
    print(name, len(state), "state entries; tokens", tuple(tokens.shape),
          "CLS", tuple(cls.shape), "repeat OK; technical check only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(CHECKSUMS))
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    check(args.candidate, args.checkpoint)
