import math

import torch
import torch.nn.functional as F


FLOW_RELATIVE_SCALE = 0.23796844


def _as_bchw(tensor, channels):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("codec input must be a torch.Tensor")
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[1] != channels:
        raise ValueError(
            f"expected BCHW tensor with {channels} channels, got {tuple(tensor.shape)}"
        )
    return tensor


def _require_finite(tensor, name):
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf")


def _require_finite_range(tensor, minimum, maximum, name):
    _require_finite(tensor, name)
    actual_min = tensor.min().item()
    actual_max = tensor.max().item()
    if actual_min < minimum or actual_max > maximum:
        raise ValueError(
            f"{name} must be in [{minimum}, {maximum}], "
            f"got [{actual_min}, {actual_max}]"
        )


def _depth_parameters(reference, depth_min_m, depth_max_m):
    depth_min_m = float(depth_min_m)
    depth_max_m = float(depth_max_m)
    if (
        not math.isfinite(depth_min_m)
        or not math.isfinite(depth_max_m)
        or depth_min_m <= 0
        or depth_max_m <= depth_min_m
    ):
        raise ValueError("depth range must satisfy 0 < depth_min_m < depth_max_m")
    log2_range = torch.log2(reference.new_tensor(depth_max_m / depth_min_m))
    return depth_min_m, depth_max_m, log2_range


def _resize_with_pad(tensor, output_size, fill):
    """Scale-preserving resize + centre pad, matching utils.transforms.resize_with_pad.

    The RGB world-model target goes through resize_with_pad, so an auxiliary target
    that is merely stretched to output_size would be pixel-misaligned with it on any
    non-square dataset (e.g. RoboDojo's 4:3 frames get letterboxed in RGB but not in
    a plain interpolate). Square inputs are unaffected: the aspect
    ratio already matches, so no padding is added and the result is identical to a
    direct interpolate.
    """
    target_height, target_width = output_size
    height, width = tensor.shape[-2:]
    scale = min(target_height / height, target_width / width)
    new_height, new_width = int(height * scale), int(width * scale)
    resized = F.interpolate(
        tensor, size=(new_height, new_width), mode="bilinear", align_corners=False
    )
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    return F.pad(
        resized,
        (left, target_width - new_width - left, top, target_height - new_height - top),
        value=fill,
    )


def _encode_depth_channel(depth_m, output_size, depth_min_m, depth_max_m):
    depth_m = _as_bchw(depth_m, channels=1).float()
    _require_finite(depth_m, "depth_m")
    depth_min_m, depth_max_m, log2_range = _depth_parameters(
        depth_m, depth_min_m, depth_max_m
    )
    depth_m = depth_m.clamp(depth_min_m, depth_max_m)
    # Padding with depth_min_m encodes to -1, the same value the RGB target's black
    # letterbox encodes to, so both channels mark the padded band identically.
    depth_m = _resize_with_pad(depth_m, output_size, fill=depth_min_m)
    x = torch.log2(depth_m / depth_min_m) / log2_range
    return x.mul(2).sub(1)


def encode_depth(depth_m, *, depth_min_m, depth_max_m, output_size=(512, 512)):
    return _encode_depth_channel(
        depth_m, output_size, depth_min_m, depth_max_m
    ).repeat(1, 3, 1, 1)


def decode_depth(vae_image, *, depth_min_m, depth_max_m):
    image = _as_bchw(vae_image, channels=3).float()
    depth_min_m, _, log2_range = _depth_parameters(
        image, depth_min_m, depth_max_m
    )
    x = image.add(1).div(2).mean(dim=1, keepdim=True)
    return depth_min_m * torch.pow(2.0, log2_range * x)


def encode_flow(flow_px, output_size=(512, 512)):
    flow = _as_bchw(flow_px, channels=2).float()
    _require_finite(flow, "flow_px")
    height, width = flow.shape[-2:]
    u = ((flow[:, 0] / width) / FLOW_RELATIVE_SCALE).clamp(-1, 1)
    v = ((flow[:, 1] / height) / FLOW_RELATIVE_SCALE).clamp(-1, 1)
    image_01 = torch.stack(
        (u.mul(0.5).add(0.5), v.mul(0.5).add(0.5), torch.full_like(u, 0.5)),
        dim=1,
    )
    image_01 = _resize_with_pad(image_01, output_size, fill=0.5)
    return image_01.mul(2).sub(1)


def decode_flow(vae_image, pixel_size=None):
    image = _as_bchw(vae_image, channels=3).float().add(1).div(2)
    relative = torch.stack(
        (
            (image[:, 0] * 2 - 1) * FLOW_RELATIVE_SCALE,
            (image[:, 1] * 2 - 1) * FLOW_RELATIVE_SCALE,
        ),
        dim=1,
    )
    if pixel_size is None:
        return relative
    height, width = pixel_size
    scale = relative.new_tensor([width, height]).view(1, 2, 1, 1)
    return relative * scale


def encode_depth_flow(
    depth_m,
    flow_px,
    *,
    depth_min_m,
    depth_max_m,
    output_size=(512, 512),
):
    depth = _encode_depth_channel(
        depth_m, output_size, depth_min_m, depth_max_m
    )
    flow = _as_bchw(flow_px, channels=2).float()
    _require_finite(flow, "flow_px")
    if depth.shape[0] != flow.shape[0]:
        raise ValueError("depth and flow batch sizes must match")

    height, width = flow.shape[-2:]
    relative = torch.stack(
        (
            ((flow[:, 0] / width) / FLOW_RELATIVE_SCALE).clamp(-1, 1),
            ((flow[:, 1] / height) / FLOW_RELATIVE_SCALE).clamp(-1, 1),
        ),
        dim=1,
    )
    # Zero displacement in the padded band, matching the depth channel's -1 marker.
    relative = _resize_with_pad(relative, output_size, fill=0.0)
    return torch.cat((depth, relative), dim=1)


def decode_depth_flow(
    vae_image,
    *,
    depth_min_m,
    depth_max_m,
    pixel_size=None,
):
    image = _as_bchw(vae_image, channels=3).float()
    depth_min_m, _, log2_range = _depth_parameters(
        image, depth_min_m, depth_max_m
    )
    depth_m = depth_min_m * torch.pow(
        2.0,
        log2_range * image[:, :1].add(1).div(2),
    )
    flow = image[:, 1:3] * FLOW_RELATIVE_SCALE
    if pixel_size is not None:
        height, width = pixel_size
        flow = flow * flow.new_tensor([width, height]).view(1, 2, 1, 1)
    return {"depth_m": depth_m, "flow": flow}
