"""The only trainable backbone choices are none, matched QKV adapters, or all."""
import hashlib

import torch
from torch import nn

from .protocol import require


def configure_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable, check the installed torch build")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    return device


def add_lora(backbone, rank, cfg):
    from peft import LoraConfig, inject_adapter_in_model

    target = cfg["lora"]["target"]
    alpha = rank * cfg["lora"]["scale"]
    names = [f"blocks.{i}.{target}" for i in range(cfg["blocks"])]
    dim = cfg["feature_dim"]
    require(len(backbone.blocks) == len(names), "wrong ViT depth")
    for name in names:
        layer = backbone.get_submodule(name)
        require(isinstance(layer, nn.Linear) and layer.weight.shape == (3*dim, dim),
                "expected a fused QKV projection at " + name)
    params = LoraConfig(r=rank, lora_alpha=alpha, target_modules=names, bias="none",
                        lora_dropout=0.0, use_rslora=False, init_lora_weights=True)
    backbone = inject_adapter_in_model(params, backbone)
    allowed = set()
    for name in names:
        layer = backbone.get_submodule(name)
        a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
        require(a.shape == (rank, dim) and b.shape == (3*dim, rank)
                and layer.scaling["default"] == 1 and torch.count_nonzero(b) == 0,
                "invalid LoRA shape, scaling or initialization")
        allowed.update((id(a), id(b)))
    require({id(p) for p in backbone.parameters() if p.requires_grad} == allowed,
            "expected only the two adapter matrices per block")
    return backbone, dict(target=target, layers=len(names), rank=rank, alpha=alpha,
                          scale=alpha / rank, dropout=0.0, bias="none")


class Model(nn.Module):
    def __init__(self, backbone, classes, method, cfg):
        super().__init__()
        require(method in ("raw", "lp", "r8", "r16", "random"), "unknown method")
        self.method = method
        self.dim = cfg["feature_dim"]
        self.classes = classes
        self.lora = None
        backbone.requires_grad_(method == "random")
        # Same classifier start in both ranks and LP. Initialize adapters afterwards.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"])
            self.head = None if method == "raw" else nn.Linear(self.dim, classes)
            if method in ("r8", "r16"):
                backbone, self.lora = add_lora(backbone, int(method[1:]), cfg)
        self.backbone = backbone
        self.eval()
        self.counts = self.audit(cfg)

    def train(self, mode=True):
        super().train(mode)
        if self.method in ("lp", "raw"):
            self.backbone.eval()
        return self

    def audit(self, cfg):
        active = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.backbone.parameters())
        head = 0 if self.head is None else sum(p.numel() for p in self.head.parameters()
                                               if p.requires_grad)
        expected = total if self.method == "random" else 0
        if self.lora:
            expected = cfg["blocks"] * self.lora["rank"] * self.dim * 4
        require(active == expected and head == (0 if self.method == "raw" else
                                                (self.dim + 1) * self.classes),
                "trainable parameter mismatch")
        return {"backbone_trainable": active, "head_trainable": head,
                "backbone_frozen": total - active}

    def trainable(self):
        return {k: p for k, p in self.named_parameters() if p.requires_grad}

    def frozen_digest(self):
        """Include buffers as well as weights. Never export raw tensors."""
        state = hashlib.sha256()
        for name, tensor in self.backbone.state_dict(keep_vars=True).items():
            if not tensor.requires_grad:
                state.update(name.encode())
                state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return state.hexdigest()

    def encode(self, x):
        features = self.backbone(x)
        require(features.shape == (x.shape[0], self.dim), "expected B x D CLS")
        return features

    def forward(self, x):
        return self.head(self.encode(x))
