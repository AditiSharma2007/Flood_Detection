#!/usr/bin/env python3
"""
Flood Detection: Production Inference Engine.
Performs TTA + multi-scale crop ensemble inference on single images or directories,
with low-light CLAHE augmentation and an out-of-domain non-disaster guard.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
from PIL import Image
import torch
import torchvision.transforms.functional as TF
from torchvision import models

from src.model import load_flood_detector, get_device
from src.transforms import make_crops, get_eval_transform, _NORM
from lighting_utils import lighting_views, luminance_stats, needs_lighting_boost

# ── Out-of-Domain Guard: Non-Disaster Objects, Indoor & Human Filter ──────────
IMAGENET_CACHE = os.path.expanduser(r"~/.cache/torch/hub/checkpoints/mobilenet_v2-7ebf99e0.pth")

NON_DISASTER_OBJECT_CLASSES = {
    # Clothing / human attire / dresses / portraits (gowns, shirts, suits, etc.)
    411, 434, 445, 451, 452, 453, 455, 457, 459, 465, 474, 501, 514, 515,
    556, 559, 568, 578, 595, 596, 601, 610, 614, 617, 638, 639, 652, 687,
    689, 697, 748, 775, 781, 782, 788, 793, 806, 834, 838, 841, 853, 854,
    869, 878, 887, 893, 904, 906, 921, 981,
    # Jewelry, personal accessories, tableware & domestic artifacts
    470, 494, 499, 505, 584, 619, 647, 679, 711, 725, 728, 738, 773, 849, 850, 855, 857, 883,
    # Indoor home/office objects, furniture, appliances & electronics
    409, 448, 454, 508, 526, 527, 528, 548, 553, 598, 620, 659, 664, 668, 722, 759,
    765, 801, 831, 851, 898, 907, 916,
}

_DOMAIN_GUARD_CACHE: dict[str, torch.nn.Module | None] = {}
_DEFAULT_DETECTOR_CACHE: dict[str, torch.nn.Module] = {}


def load_domain_guard(device: torch.device):
    key = str(device)
    if key in _DOMAIN_GUARD_CACHE:
        return _DOMAIN_GUARD_CACHE[key]

    guard = None
    if os.path.exists(IMAGENET_CACHE):
        try:
            m = models.mobilenet_v2(weights=None)
            m.load_state_dict(torch.load(IMAGENET_CACHE, map_location=device, weights_only=True))
            m.to(device).eval()
            guard = m
        except Exception:
            guard = None
    _DOMAIN_GUARD_CACHE[key] = guard
    return guard


def is_non_disaster_scene(img_rgb: Image.Image, device: torch.device) -> tuple[bool, str]:
    guard = load_domain_guard(device)
    if guard is None:
        return False, ""
    t = _NORM(TF.to_tensor(img_rgb.resize((224, 224), Image.BILINEAR))).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(guard(t), dim=1)[0]
        top5 = torch.topk(probs, 5)
        top5_indices = top5.indices.tolist()
        top5_probs = top5.values.tolist()

    for idx, p in zip(top5_indices, top5_probs):
        if idx in NON_DISASTER_OBJECT_CLASSES and p >= 0.02:
            return True, f"Non-Disaster Object #{idx} ({p*100:.1f}%)"
    return False, ""


def predict_single(detector: torch.nn.Module, image_path: str, device: torch.device, threshold: float = 0.5) -> dict:
    """
    Runs TTA + multi-scale ensemble inference on a single image.
    Returns:
        dict with status, confidence, probabilities, and prediction.
    """
    image_path = os.path.expanduser(image_path.strip("'\""))

    if not os.path.exists(image_path):
        return {"error": f"File not found: {image_path}"}

    try:
        with Image.open(image_path) as img:
            img_rgb = img.convert("RGB")
    except OSError as e:
        if e.errno == 22 or "cloud" in str(e).lower():
            return {
                "error": (
                    f"Microsoft OneDrive 'Files On-Demand' cloud placeholder is not downloaded locally: {image_path}. "
                    "Right-click the file in Explorer -> 'Always keep on this device'."
                )
            }
        return {"error": f"Failed to load image {image_path}: {e}"}
    except Exception as e:
        return {"error": f"Failed to load image {image_path}: {e}"}

    # Guard: Non-Disaster & Out-of-Domain Filter (Objects, Indoor, UI, Human Attire)
    is_non_disaster, ood_reason = is_non_disaster_scene(img_rgb, device)
    if is_non_disaster:
        return {
            "image_path": image_path,
            "prediction": "Normal",
            "status": "NORMAL / NON-FLOOD",
            "confidence_pct": 100.0,
            "flood_prob_pct": 0.0,
            "normal_prob_pct": 100.0,
            "is_flood": False,
            "lighting_boost": False,
            "ood_reason": ood_reason,
        }

    mean_y, std_y = luminance_stats(img_rgb)
    views = lighting_views(img_rgb)
    low_light = needs_lighting_boost(img_rgb)
    eval_tf = get_eval_transform()

    # ── Inference: Primary Full-Scene with TTA + Multi-View Context ───────────
    main_tensor = eval_tf(img_rgb).unsqueeze(0).to(device)
    flip_tensor = eval_tf(img_rgb.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0).to(device)

    with torch.no_grad():
        main_logits = detector(main_tensor)
        flip_logits = detector(flip_tensor)
        main_probs = (torch.softmax(main_logits, dim=1)[0] + torch.softmax(flip_logits, dim=1)[0]) / 2.0

        crops = []
        for view in views:
            crops.extend(make_crops(view))
        batch = torch.stack(crops).to(device)
        crop_logits = detector(batch)
        crop_probs = torch.softmax(crop_logits, dim=1).mean(dim=0)

        # Weighted decision: 70% primary full scene, 30% multi-crop context
        final_probs = 0.70 * main_probs + 0.30 * crop_probs

        flood_prob = final_probs[0].item() * 100.0
        normal_prob = final_probs[1].item() * 100.0

    is_flood = (flood_prob / 100.0) >= threshold
    status = "FLOODING DETECTED" if is_flood else "NORMAL / NON-FLOOD"
    confidence = flood_prob if is_flood else normal_prob

    return {
        "image_path": image_path,
        "prediction": "Flooding" if is_flood else "Normal",
        "status": status,
        "confidence_pct": round(confidence, 2),
        "flood_prob_pct": round(flood_prob, 2),
        "normal_prob_pct": round(normal_prob, 2),
        "is_flood": is_flood,
        "lighting_boost": low_light,
        "mean_y": round(mean_y, 1),
        "std_y": round(std_y, 1),
    }


def print_result(res: dict):
    if "error" in res:
        print(f"❌ ERROR: {res['error']}")
        return

    print("=" * 50)
    print(f"IMAGE: {res['image_path']}")
    if res["is_flood"]:
        print(f"🚨 RESULT: {res['status']} ({res['confidence_pct']:.2f}% confidence)")
    else:
        print(f"✅ RESULT: {res['status']} ({res['confidence_pct']:.2f}% confidence)")
    print(f"Detailed Probabilities: Flood={res['flood_prob_pct']:.2f}%, Normal={res['normal_prob_pct']:.2f}%")
    if res.get("lighting_boost"):
        print(
            f"Lighting: low brightness/contrast "
            f"(Y mean={res['mean_y']:.0f}, std={res['std_y']:.0f}) — CLAHE TTA applied"
        )
    print("=" * 50)


def predict(image_path: str, threshold: float = 0.5):
    """Convenience wrapper for single-image prediction using default model and device."""
    device = get_device()
    key = str(device)
    if key not in _DEFAULT_DETECTOR_CACHE:
        _DEFAULT_DETECTOR_CACHE[key] = load_flood_detector(device=device)
    res = predict_single(_DEFAULT_DETECTOR_CACHE[key], image_path, device, threshold=threshold)
    print_result(res)
    return res


def main():
    parser = argparse.ArgumentParser(description="Flood Detection Multi-Crop Inference")
    parser.add_argument("input_path", nargs="?", default=None, help="Path to image file or directory of images")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification probability threshold for flooding (default: 0.5)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Inference device")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    parser.add_argument("--model-path", type=str, default=None, help="Custom model checkpoint path")

    args = parser.parse_args()

    device = get_device(args.device)
    try:
        detector = load_flood_detector(checkpoint_path=args.model_path, device=device)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.input_path is not None:
        args.input_path = args.input_path.strip("'\"")

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if args.input_path is None:
        local_base = os.path.join(os.path.dirname(__file__), "data", "AlleyFloodNet", "flood_test_")
        external_base = r"D:\Flood_Detection_Data\AlleyFloodNet\flood_test_"
        base_dir = local_base if os.path.exists(local_base) else external_base

        sample_normal = os.path.join(base_dir, "non_flooded")
        sample_flood = os.path.join(base_dir, "flooded")
        sample_images = []

        if os.path.exists(sample_normal):
            sample_images.extend([os.path.join(sample_normal, f) for f in os.listdir(sample_normal)[:2] if f.lower().endswith(valid_exts)])
        if os.path.exists(sample_flood):
            sample_images.extend([os.path.join(sample_flood, f) for f in os.listdir(sample_flood)[:2] if f.lower().endswith(valid_exts)])

        if not sample_images:
            test_dir = os.path.join(os.path.dirname(__file__), "test_images")
            if os.path.exists(test_dir):
                sample_images = [os.path.join(test_dir, f) for f in os.listdir(test_dir)[:4] if f.lower().endswith(valid_exts)]

        targets = sample_images
    elif os.path.isdir(args.input_path):
        targets = [os.path.join(args.input_path, f) for f in sorted(os.listdir(args.input_path)) if f.lower().endswith(valid_exts)]
    else:
        targets = [args.input_path]

    results = []
    for img_p in targets:
        res = predict_single(detector, img_p, device, threshold=args.threshold)
        results.append(res)
        if not args.json:
            print_result(res)

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
