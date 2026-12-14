#!/usr/bin/env python3
"""Export a fixed-shape DINOv2 SALAD ONNX graph for TensorRT."""
import argparse
import math
import os
import sys
from pathlib import Path

# DINOv2 selects xFormers attention at import time when it is installed.
# xFormers kernels cannot be exported to ONNX, so use the plain PyTorch path.
os.environ.setdefault("XFORMERS_DISABLED", "1")

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from models.aggregators.salad import SALAD  # noqa: E402
from models.backbones.dinov2 import DINOV2_ARCHS, DINOv2  # noqa: E402

OFFICIAL_CHECKPOINT_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"
PATCH_SIZE = 14
SINKHORN_ITERATIONS = 3  # SALAD.forward() calls get_matching_probs(..., 3).


def safe_normalize(value, dim):
    """L2 normalization that cannot overflow when TensorRT runs it in FP16."""
    scale = torch.amax(torch.abs(value), dim=dim, keepdim=True)
    scale = torch.clamp(scale, min=1e-8)
    scaled = value / scale
    squared_norm = torch.sum(scaled * scaled, dim=dim, keepdim=True)
    return scaled / torch.sqrt(torch.clamp(squared_norm, min=1e-8))


def stable_logsumexp(value, dim):
    """Max-shifted logsumexp, so exp() stays in [0, 1] when TensorRT runs it in FP16."""
    peak = torch.amax(value, dim=dim, keepdim=True)
    total = torch.sum(torch.exp(value - peak), dim=dim, keepdim=True)
    return (peak + torch.log(total)).squeeze(dim)


class DinoSalad(nn.Module):
    """Backbone and aggregator with the attribute names of VPRModel, so checkpoints load as-is."""

    def __init__(self, backbone_arch, agg_config):
        super().__init__()
        self.backbone = DINOv2(
            model_name=backbone_arch,
            num_trainable_blocks=4,
            norm_layer=True,
            return_token=True,
            pretrained=False,
        )
        self.aggregator = SALAD(**agg_config)

    def forward(self, image):
        return self.aggregator(self.backbone(image))


class DINOv2Fixed(nn.Module):
    """DINOv2 forward for one input size, with the positional embedding precomputed."""

    def __init__(self, backbone, height, width):
        super().__init__()
        vit = backbone.model
        if getattr(vit, "num_register_tokens", 0):
            raise ValueError("DINOv2 models with register tokens are not supported by SALAD")
        self.vit = vit
        self.norm_layer = backbone.norm_layer
        self.num_channels = backbone.num_channels
        self.grid_height = height // PATCH_SIZE
        self.grid_width = width // PATCH_SIZE
        tokens = vit.pos_embed.new_zeros(1, 1 + self.grid_height * self.grid_width, vit.embed_dim)
        with torch.no_grad():
            # prepare_tokens_with_masks() unpacks the image as (B, C, w, h) and passes
            # the height as `w`; keep that argument order to get the same embedding.
            pos_embed = vit.interpolate_pos_encoding(tokens, height, width)
        self.register_buffer("pos_embed", pos_embed.detach().clone(), persistent=False)

    def forward(self, image):
        vit = self.vit
        x = vit.patch_embed(image)
        x = torch.cat((vit.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        for block in vit.blocks:
            x = block(x)
        if self.norm_layer:
            x = vit.norm(x)
        token = x[:, 0]
        features = x[:, 1:].reshape(x.shape[0], self.grid_height, self.grid_width, self.num_channels)
        return features.permute(0, 3, 1, 2), token


class SALADFixed(nn.Module):
    """SALAD forward without in-place writes and with FP16-safe reductions."""

    def __init__(self, salad, num_tokens):
        super().__init__()
        self.salad = salad
        num_clusters = salad.num_clusters
        if num_tokens <= num_clusters:
            raise ValueError(
                f"SALAD needs more patches ({num_tokens}) than clusters ({num_clusters}); use a larger image"
            )
        # Constant log-weights of get_matching_probs() for this fixed number of tokens.
        self.norm = -math.log(num_tokens + num_clusters)
        log_a = torch.full((1, num_clusters + 1), self.norm)
        log_a[:, -1] += math.log(num_tokens - num_clusters)
        self.register_buffer("log_a", log_a, persistent=False)

    def forward(self, features, token):
        salad = self.salad
        cluster_features = salad.cluster_features(features).flatten(2)  # [B, l, n]
        scores = salad.score(features).flatten(2)  # [B, m, n]
        token = salad.token_features(token)  # [B, g]

        # Sinkhorn iterations of get_matching_probs() with the dustbin row appended.
        batch, _, num_tokens = scores.shape
        dustbin = salad.dust_bin.to(scores.dtype).reshape(1, 1, 1).expand(batch, 1, num_tokens)
        cost = torch.cat([scores, dustbin], dim=1)  # [B, m + 1, n]
        u = torch.zeros_like(cost[:, :, 0])
        v = torch.zeros_like(cost[:, 0, :])
        for _ in range(SINKHORN_ITERATIONS):
            u = self.log_a - stable_logsumexp(cost + v.unsqueeze(1), dim=2)
            v = self.norm - stable_logsumexp(cost + u.unsqueeze(2), dim=1)
        assignment = torch.exp(cost[:, :-1, :] + u[:, :-1].unsqueeze(2) + v.unsqueeze(1) - self.norm)

        # Same as (cluster_features[:, :, None] * assignment[:, None]).sum(-1), without the
        # [B, l, m, n] intermediate.
        aggregated = torch.bmm(cluster_features, assignment.transpose(1, 2))  # [B, l, m]
        descriptor = torch.cat(
            [safe_normalize(token, dim=-1), safe_normalize(aggregated, dim=1).flatten(1)], dim=-1
        )
        return safe_normalize(descriptor, dim=-1)


class DinoSaladFixed(nn.Module):
    def __init__(self, model, height, width):
        super().__init__()
        self.backbone = DINOv2Fixed(model.backbone, height, width)
        num_tokens = self.backbone.grid_height * self.backbone.grid_width
        self.aggregator = SALADFixed(model.aggregator, num_tokens)

    def forward(self, image):
        features, token = self.backbone(image)
        return self.aggregator(features, token)


def load_checkpoint(path):
    if path is None:
        state_dict = torch.hub.load_state_dict_from_url(
            OFFICIAL_CHECKPOINT_URL, map_location="cpu", weights_only=True
        )
    else:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def infer_config(state_dict):
    """Read the backbone and SALAD sizes from the checkpoint tensors."""
    try:
        num_channels = state_dict["aggregator.score.0.weight"].shape[1]
        agg_config = {
            "num_channels": num_channels,
            "num_clusters": state_dict["aggregator.score.3.weight"].shape[0],
            "cluster_dim": state_dict["aggregator.cluster_features.3.weight"].shape[0],
            "token_dim": state_dict["aggregator.token_features.2.weight"].shape[0],
        }
    except KeyError as error:
        raise RuntimeError(f"not a DINOv2 SALAD checkpoint, missing {error}") from None
    backbones = {channels: name for name, channels in DINOV2_ARCHS.items()}
    if num_channels not in backbones:
        raise RuntimeError(f"no DINOv2 backbone has {num_channels} channels")
    return backbones[num_channels], agg_config


def build_model(state_dict):
    backbone_arch, agg_config = infer_config(state_dict)
    model = DinoSalad(backbone_arch, agg_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [key for key in unexpected if key.startswith(("backbone.", "aggregator."))]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.eval(), backbone_arch, agg_config


def check_fixed_model(model, fixed, image):
    with torch.no_grad():
        reference = model(image)
        result = fixed(image)
    max_error = (reference - result).abs().max().item()
    min_cosine = torch.nn.functional.cosine_similarity(reference, result, dim=-1).min().item()
    print(f"check against the original model: max abs error {max_error:.3e}, min cosine {min_cosine:.7f}")
    if max_error > 1e-3 or min_cosine < 0.9999:
        raise RuntimeError("export model does not match the original model; use --skip-check to export anyway")


def resolve(path, repo_root):
    return path if path is None or path.is_absolute() else repo_root / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, help="SALAD checkpoint (default: download dino_salad.ckpt)")
    parser.add_argument("--out", type=Path, default=Path("weights/onnx"))
    parser.add_argument("--name", help="ONNX file name without extension (default: checkpoint name)")
    parser.add_argument("--height", type=int, default=322)
    parser.add_argument("--width", type=int, default=322)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-check", action="store_true", help="do not compare with the original model")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be at least 1")
    if args.height % PATCH_SIZE or args.width % PATCH_SIZE:
        parser.error(f"--height and --width must be multiples of {PATCH_SIZE}")
    if args.opset < 17:
        parser.error("--opset must be at least 17 so that TensorRT runs LayerNorm in FP32")
    args.out = resolve(args.out, REPO_ROOT)
    args.ckpt = resolve(args.ckpt, REPO_ROOT)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    state_dict = load_checkpoint(args.ckpt)
    model, backbone_arch, agg_config = build_model(state_dict)
    model = model.to(device)
    fixed = DinoSaladFixed(model, args.height, args.width).eval().to(device)
    descriptor_dim = agg_config["num_clusters"] * agg_config["cluster_dim"] + agg_config["token_dim"]
    print(
        f"{backbone_arch} + SALAD(clusters={agg_config['num_clusters']}, cluster_dim={agg_config['cluster_dim']}, "
        f"token_dim={agg_config['token_dim']}), descriptor dim {descriptor_dim}"
    )

    image = torch.randn(args.batch, 3, args.height, args.width, device=device)
    if not args.skip_check:
        check_fixed_model(model, fixed, image)

    name = args.name or (args.ckpt.stem if args.ckpt else "dino_salad")
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"{name}.onnx"
    parameter_bytes = sum(p.numel() * p.element_size() for p in fixed.parameters())
    torch.onnx.export(
        fixed,
        (image,),
        output,
        input_names=["image"],
        output_names=["descriptor"],
        opset_version=args.opset,
        dynamo=True,
        # A single .onnx file is limited to 2 GiB by protobuf.
        external_data=parameter_bytes > (1 << 31) - (64 << 20),
    )
    print(
        f"wrote {output}: image [{args.batch}, 3, {args.height}, {args.width}]"
        f" -> descriptor [{args.batch}, {descriptor_dim}]"
    )


if __name__ == "__main__":
    main()
