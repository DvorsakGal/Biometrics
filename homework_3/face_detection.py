"""Part 1: Viola-Jones Face Detection, Parameter Optimization, and IoU Evaluation.

This module implements:
1. Dataset loading for CelebA-HQ-small (with primary-face deduplication for the
   28 images that contain secondary background/artifact annotations).
2. Intersection over Union (IoU) and detection summary metrics.
3. Configurable Viola-Jones (Haar Cascade) face detector supporting:
   - Single-cascade detection with selectable cascade XML, preprocessing
     (none / equalizeHist / CLAHE), scaleFactor, minNeighbors, minSize,
     and multi-box selection strategy (largest area vs. highest cascade weight).
   - Multi-cascade fallback (primary frontal -> secondary frontal ->
     left/right profile cascade via horizontal flip) to recover semi-profile
     and partially occluded faces.
   - Training-only bounding-box geometry calibration (4-parameter affine
     alignment fitted strictly on training true positives to compensate for
     Viola-Jones's square 1:1 base window vs. portrait 0.73:1 face annotations).
4. Systematic parameter optimization strictly on the training split.
5. Final evaluation on the held-out test split, saving detected bounding boxes
   (for reuse in Part 3: full recognition pipeline) and diagnostic plots.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Data structures & paths
# ---------------------------------------------------------------------------

Box = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass(frozen=True)
class FaceSample:
    """Single unique image sample with its primary ground-truth face box."""

    idx: str
    identity: int
    gt_box: Box
    split: str
    image_path: str
    num_raw_rows: int


@dataclass(frozen=True)
class VJConfig:
    """Hyperparameters for single-cascade Viola-Jones detection."""

    cascade: str = "haarcascade_frontalface_default.xml"
    preprocessing: str = "none"  # "none", "equalize_hist", "clahe"
    scale_factor: float = 1.10
    min_neighbors: int = 5
    min_size: int = 200
    selection: str = "largest"  # "largest" or "highest_weight"


@dataclass(frozen=True)
class BoxCalibration:
    """Relative affine adjustment mapping a detected box (x, y, w, h) to:
        x' = x + dx * w
        y' = y + dy * h
        w' = rw * w
        h' = rh * h
    Fitted exclusively on training-split true positives.
    """

    dx: float = 0.0
    dy: float = 0.0
    rw: float = 1.0
    rh: float = 1.0

    def apply(self, box: Box, img_w: int = 1024, img_h: int = 1024) -> Box:
        x, y, w, h = box
        nx = int(round(x + self.dx * w))
        ny = int(round(y + self.dy * h))
        nw = max(1, int(round(self.rw * w)))
        nh = max(1, int(round(self.rh * h)))
        # Keep coordinates valid within reasonable image bounds
        nx = max(0, min(nx, img_w - 1))
        ny = max(0, min(ny, img_h - 1))
        return (nx, ny, nw, nh)


def resolve_haarcascades_dir() -> Path:
    """Locate OpenCV Haar cascade XML directory portably across pip/conda."""
    candidates: List[Path] = []
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidates.append(Path(cv2.data.haarcascades))
    prefix = Path(sys.prefix)
    for version_dir in ("opencv5", "opencv4", "opencv"):
        candidates.append(prefix / "share" / version_dir / "haarcascades")
    for p in candidates:
        if p.is_dir() and (p / "haarcascade_frontalface_default.xml").is_file():
            return p
    raise FileNotFoundError(
        "Could not locate OpenCV haarcascades directory. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


# ---------------------------------------------------------------------------
# Dataset loading & IoU metrics
# ---------------------------------------------------------------------------


def load_celeba_dataset(
    csv_path: str | Path = "data/CelebA-HQ-small.csv",
    img_dir: str | Path = "data/CelebA-HQ-small",
) -> Tuple[List[FaceSample], List[FaceSample], Dict[str, int]]:
    """Load train and test splits, keeping the primary (largest) GT face per image.

    CelebA-HQ-small.csv has 887 rows covering 856 unique 1024x1024 portrait
    images; 28 images contain 1-3 extra tiny secondary boxes (ears/background).
    Keeping the largest box per unique image ensures a clean 1-to-1 evaluation
    for single-subject face detection and recognition.
    """
    csv_path = Path(csv_path)
    img_dir = Path(img_dir)

    by_idx: Dict[str, List[dict]] = defaultdict(list)
    total_rows = 0
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            by_idx[row["idx"]].append(row)
            total_rows += 1

    train_samples: List[FaceSample] = []
    test_samples: List[FaceSample] = []
    dup_images = 0

    for idx, rlist in sorted(by_idx.items(), key=lambda kv: int(kv[0])):
        if len(rlist) > 1:
            dup_images += 1
        primary = max(rlist, key=lambda r: int(r["width"]) * int(r["height"]))
        sample = FaceSample(
            idx=idx,
            identity=int(primary["identity"]),
            gt_box=(
                int(primary["x_1"]),
                int(primary["y_1"]),
                int(primary["width"]),
                int(primary["height"]),
            ),
            split=primary["split"].strip(),
            image_path=str(img_dir / f"{idx}.jpg"),
            num_raw_rows=len(rlist),
        )
        if sample.split == "train":
            train_samples.append(sample)
        else:
            test_samples.append(sample)

    stats = {
        "total_csv_rows": total_rows,
        "unique_images": len(by_idx),
        "images_with_duplicate_rows": dup_images,
        "train_images": len(train_samples),
        "test_images": len(test_samples),
    }
    return train_samples, test_samples, stats


def compute_iou(box_a: Optional[Box], box_b: Box) -> float:
    """Compute Intersection over Union (IoU) between two (x, y, w, h) boxes."""
    if box_a is None:
        return 0.0
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0

    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = aw * ah + bw * bh - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def summarize_iou_metrics(
    ious: Sequence[float],
    detected_flags: Sequence[bool],
    elapsed_sec: float,
) -> Dict[str, float]:
    """Compute standard face detection evaluation metrics."""
    arr = np.asarray(ious, dtype=np.float64)
    det = np.asarray(detected_flags, dtype=bool)
    n = len(arr)
    n_det = int(det.sum())
    det_ious = arr[det]

    return {
        "num_images": n,
        "num_detected": n_det,
        "detection_rate": float(n_det / n) if n > 0 else 0.0,
        "mean_iou": float(arr.mean()) if n > 0 else 0.0,
        "std_iou": float(arr.std()) if n > 0 else 0.0,
        "median_iou": float(np.median(arr)) if n > 0 else 0.0,
        "mean_iou_detected": float(det_ious.mean()) if n_det > 0 else 0.0,
        "recall_iou_50": float((arr >= 0.50).mean()) if n > 0 else 0.0,
        "recall_iou_70": float((arr >= 0.70).mean()) if n > 0 else 0.0,
        "recall_iou_80": float((arr >= 0.80).mean()) if n > 0 else 0.0,
        "avg_time_ms": float((elapsed_sec / n) * 1000.0) if n > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Image preprocessing & Viola-Jones detection
# ---------------------------------------------------------------------------


def preprocess_gray(gray: np.ndarray, mode: str) -> np.ndarray:
    """Apply optional illumination normalization to a grayscale image."""
    if mode == "none":
        return gray
    if mode == "equalize_hist":
        return cv2.equalizeHist(gray)
    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def _select_best_box(
    rects: np.ndarray,
    weights: Optional[np.ndarray],
    selection: str,
) -> Optional[Box]:
    """Select one primary face bounding box when multiple detections occur."""
    if rects is None or len(rects) == 0:
        return None
    if selection == "highest_weight" and weights is not None and len(weights) == len(rects):
        best_idx = int(np.argmax(weights))
    else:
        areas = rects[:, 2] * rects[:, 3]
        best_idx = int(np.argmax(areas))
    x, y, w, h = rects[best_idx]
    return (int(x), int(y), int(w), int(h))


def detect_single_image(
    clf: cv2.CascadeClassifier,
    gray: np.ndarray,
    cfg: VJConfig,
) -> Optional[Box]:
    """Run a single Haar cascade on a preprocessed grayscale image."""
    min_sz = (cfg.min_size, cfg.min_size)
    if cfg.selection == "highest_weight":
        rects, _levels, weights = clf.detectMultiScale3(
            gray,
            scaleFactor=cfg.scale_factor,
            minNeighbors=cfg.min_neighbors,
            minSize=min_sz,
            outputRejectLevels=True,
        )
        return _select_best_box(
            np.asarray(rects) if len(rects) > 0 else np.empty((0, 4)),
            np.asarray(weights) if len(weights) > 0 else None,
            "highest_weight",
        )
    rects = clf.detectMultiScale(
        gray,
        scaleFactor=cfg.scale_factor,
        minNeighbors=cfg.min_neighbors,
        minSize=min_sz,
    )
    return _select_best_box(
        np.asarray(rects) if len(rects) > 0 else np.empty((0, 4)),
        None,
        "largest",
    )


def evaluate_single_config(
    cfg: VJConfig,
    samples: Sequence[FaceSample],
    preloaded_images: Dict[str, Dict[str, np.ndarray]],
    cascade_dir: Path,
) -> Tuple[Dict[str, float], List[Optional[Box]], List[float]]:
    """Evaluate one VJConfig on a dataset split using preloaded grayscale images."""
    clf = cv2.CascadeClassifier(str(cascade_dir / cfg.cascade))
    if clf.empty():
        raise RuntimeError(f"Failed to load cascade: {cfg.cascade}")

    imgs = preloaded_images[cfg.preprocessing]
    preds: List[Optional[Box]] = []
    ious: List[float] = []
    det_flags: List[bool] = []

    t0 = time.perf_counter()
    for s in samples:
        pred = detect_single_image(clf, imgs[s.idx], cfg)
        preds.append(pred)
        det_flags.append(pred is not None)
        ious.append(compute_iou(pred, s.gt_box))
    elapsed = time.perf_counter() - t0

    metrics = summarize_iou_metrics(ious, det_flags, elapsed)
    return metrics, preds, ious


# ---------------------------------------------------------------------------
# Multi-cascade fallback detector + training-only bounding-box calibration
# ---------------------------------------------------------------------------


class EnhancedViolaJonesDetector:
    """Viola-Jones detector with ordered cascade fallback and optional calibration.

    Fallback hierarchy (all pure Viola-Jones Haar cascades):
      1. Primary frontal cascade (optimized on train split).
      2. Secondary frontal cascade (complementary Haar tree/stump set).
      3. Profile face cascade on original image (left-facing) and horizontally
         flipped image (right-facing), mirroring x back to original coordinates.
      4. Relaxed primary frontal cascade (lower minNeighbors + CLAHE) as last
         resort before reporting a missed detection.
    """

    def __init__(
        self,
        primary_cfg: VJConfig,
        secondary_cfg: Optional[VJConfig] = None,
        profile_cfg: Optional[VJConfig] = None,
        cascade_dir: Optional[Path] = None,
        calibration: Optional[Dict[str, BoxCalibration]] = None,
    ) -> None:
        self.cascade_dir = cascade_dir or resolve_haarcascades_dir()
        self.primary_cfg = primary_cfg
        self.secondary_cfg = secondary_cfg
        self.profile_cfg = profile_cfg
        self.calibration = calibration or {}

        self.clf_primary = cv2.CascadeClassifier(str(self.cascade_dir / primary_cfg.cascade))
        self.clf_secondary = (
            cv2.CascadeClassifier(str(self.cascade_dir / secondary_cfg.cascade))
            if secondary_cfg is not None
            else None
        )
        self.clf_profile = (
            cv2.CascadeClassifier(str(self.cascade_dir / profile_cfg.cascade))
            if profile_cfg is not None
            else None
        )

    def detect_raw(self, gray: np.ndarray) -> Tuple[Optional[Box], str]:
        """Detect primary face and return (raw_box, source_stage_name)."""
        # Stage 1: Primary frontal cascade
        g1 = preprocess_gray(gray, self.primary_cfg.preprocessing)
        box = detect_single_image(self.clf_primary, g1, self.primary_cfg)
        if box is not None:
            return box, "primary_frontal"

        # Stage 2: Secondary frontal cascade
        if self.clf_secondary is not None and self.secondary_cfg is not None:
            g2 = preprocess_gray(gray, self.secondary_cfg.preprocessing)
            box = detect_single_image(self.clf_secondary, g2, self.secondary_cfg)
            if box is not None:
                return box, "secondary_frontal"

        # Stage 3: Profile cascade (both left-facing and mirrored right-facing)
        if self.clf_profile is not None and self.profile_cfg is not None:
            gp = preprocess_gray(gray, self.profile_cfg.preprocessing)
            cand_boxes: List[Box] = []
            b_left = detect_single_image(self.clf_profile, gp, self.profile_cfg)
            if b_left is not None:
                cand_boxes.append(b_left)
            img_w = gray.shape[1]
            b_right_flip = detect_single_image(
                self.clf_profile, cv2.flip(gp, 1), self.profile_cfg
            )
            if b_right_flip is not None:
                fx, fy, fw, fh = b_right_flip
                cand_boxes.append((img_w - (fx + fw), fy, fw, fh))
            if cand_boxes:
                best = max(cand_boxes, key=lambda b: b[2] * b[3])
                return best, "profile_fallback"

        return None, "missed"

    def calibrate_box(
        self, box: Optional[Box], source: str, img_w: int = 1024, img_h: int = 1024
    ) -> Optional[Box]:
        if box is None:
            return None
        cal = self.calibration.get(source) or self.calibration.get("default")
        if cal is None:
            return box
        return cal.apply(box, img_w=img_w, img_h=img_h)

    def fit_calibration(
        self,
        train_samples: Sequence[FaceSample],
        raw_gray_images: Dict[str, np.ndarray],
        min_tp_iou: float = 0.50,
    ) -> Dict[str, BoxCalibration]:
        """Fit relative affine box calibration strictly on training true positives.

        Uses the median of relative offsets (robust to outliers) per source
        stage, falling back to the global frontal calibration when a fallback
        stage has few training examples.
        """
        stats_by_src: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
        all_tp: List[Tuple[float, float, float, float]] = []

        for s in train_samples:
            pred, src = self.detect_raw(raw_gray_images[s.idx])
            if pred is None:
                continue
            if compute_iou(pred, s.gt_box) >= min_tp_iou:
                x, y, w, h = pred
                gx, gy, gw, gh = s.gt_box
                rel = ((gx - x) / w, (gy - y) / h, gw / w, gh / h)
                stats_by_src[src].append(rel)
                all_tp.append(rel)

        def _median_cal(rels: List[Tuple[float, float, float, float]]) -> BoxCalibration:
            arr = np.asarray(rels, dtype=np.float64)
            return BoxCalibration(
                dx=float(np.median(arr[:, 0])),
                dy=float(np.median(arr[:, 1])),
                rw=float(np.median(arr[:, 2])),
                rh=float(np.median(arr[:, 3])),
            )

        global_cal = _median_cal(all_tp) if all_tp else BoxCalibration()
        fitted: Dict[str, BoxCalibration] = {"default": global_cal}
        for src, rels in stats_by_src.items():
            # Only fit a separate calibration if enough training examples exist
            fitted[src] = _median_cal(rels) if len(rels) >= 15 else global_cal

        self.calibration = fitted
        return fitted

    def evaluate(
        self,
        samples: Sequence[FaceSample],
        raw_gray_images: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, float], Dict[str, float], List[dict]]:
        """Evaluate both raw and calibrated boxes on a dataset split."""
        raw_ious: List[float] = []
        cal_ious: List[float] = []
        det_flags: List[bool] = []
        records: List[dict] = []

        t0 = time.perf_counter()
        for s in samples:
            gray = raw_gray_images[s.idx]
            h_img, w_img = gray.shape[:2]
            raw_box, src = self.detect_raw(gray)
            cal_box = self.calibrate_box(raw_box, src, img_w=w_img, img_h=h_img)

            r_iou = compute_iou(raw_box, s.gt_box)
            c_iou = compute_iou(cal_box, s.gt_box)

            raw_ious.append(r_iou)
            cal_ious.append(c_iou)
            det_flags.append(raw_box is not None)
            records.append(
                {
                    "idx": s.idx,
                    "identity": s.identity,
                    "split": s.split,
                    "gt_box": s.gt_box,
                    "raw_box": raw_box,
                    "cal_box": cal_box,
                    "raw_iou": r_iou,
                    "cal_iou": c_iou,
                    "source": src,
                }
            )
        elapsed = time.perf_counter() - t0

        raw_metrics = summarize_iou_metrics(raw_ious, det_flags, elapsed)
        cal_metrics = summarize_iou_metrics(cal_ious, det_flags, elapsed)
        return raw_metrics, cal_metrics, records


# ---------------------------------------------------------------------------
# Grid search on training split
# ---------------------------------------------------------------------------


def preload_grayscale_variants(
    samples: Sequence[FaceSample],
    modes: Sequence[str] = ("none", "equalize_hist", "clahe"),
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load all grayscale images once and precompute preprocessing variants."""
    raw_imgs: Dict[str, np.ndarray] = {}
    for s in samples:
        im = cv2.imread(s.image_path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(f"Could not read image: {s.image_path}")
        raw_imgs[s.idx] = im

    variants: Dict[str, Dict[str, np.ndarray]] = {}
    for m in modes:
        if m == "none":
            variants[m] = raw_imgs
        else:
            variants[m] = {idx: preprocess_gray(im, m) for idx, im in raw_imgs.items()}
    return variants


def run_train_grid_search(
    train_samples: Sequence[FaceSample],
    train_variants: Dict[str, Dict[str, np.ndarray]],
    cascade_dir: Path,
    max_workers: int = 8,
) -> List[dict]:
    """Run systematic hyperparameter search strictly on the training split.

    Stage A: Coarse factorial sweep over all 4 Haar cascades x 3 preprocessings
             x core (scaleFactor, minNeighbors) at minSize=200.
    Stage B: Fine sweep over scaleFactor x minNeighbors for the 3 competitive
             cascades, plus a dedicated minSize sensitivity sweep (50..350 px).
    Stage C: Selection strategy comparison (largest area vs. highest cascade
             levelWeight via detectMultiScale3) on the top 15 configs.
    """
    cascades = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_alt_tree.xml",
    ]
    preprocessings = ["none", "equalize_hist", "clahe"]
    scale_factors = [1.03, 1.05, 1.08, 1.10, 1.15, 1.20]
    min_neighbors_list = [1, 2, 3, 5, 7, 10]
    min_sizes = [50, 100, 150, 200, 250, 300, 350]

    prev_threads = cv2.getNumThreads()
    # Avoid OpenCV internal thread oversubscription inside ThreadPoolExecutor
    cv2.setNumThreads(1)

    def _eval_batch(cfgs: Sequence[VJConfig], stage_name: str) -> List[dict]:
        out: List[dict] = []
        t0 = time.perf_counter()
        print(
            f"Running {stage_name}: {len(cfgs)} configs on {len(train_samples)} train images...",
            flush=True,
        )

        def _eval_one(cfg: VJConfig) -> dict:
            metrics, _, _ = evaluate_single_config(cfg, train_samples, train_variants, cascade_dir)
            row = asdict(cfg)
            row.update(metrics)
            return row

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for i, row in enumerate(pool.map(_eval_one, cfgs), start=1):
                out.append(row)
                if i % 30 == 0 or i == len(cfgs):
                    print(
                        f"  [{stage_name}] {i}/{len(cfgs)} done ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        return out

    try:
        # Stage A: Broad sweep over cascades x preprocessings x core (sf, mn)
        stage_a_set = {
            VJConfig(c, pp, sf, mn, 200, "largest")
            for c in cascades
            for pp in preprocessings
            for sf in (1.05, 1.10, 1.15)
            for mn in (3, 5, 7)
        }
        results = _eval_batch(sorted(stage_a_set, key=lambda x: tuple(asdict(x).values())), "Stage-A")
        evaluated = set(stage_a_set)

        # Pick best preprocessing on train for Stage-B dense sweep
        best_a = max(results, key=lambda r: (r["mean_iou"], r["recall_iou_50"]))
        best_pp = best_a["preprocessing"]

        # Stage B: Dense (scaleFactor x minNeighbors) for the 3 competitive cascades
        stage_b_set = {
            VJConfig(c, best_pp, sf, mn, 200, "largest")
            for c in cascades[:3]
            for sf in scale_factors
            for mn in min_neighbors_list
        } - evaluated
        results.extend(_eval_batch(sorted(stage_b_set, key=lambda x: str(x)), "Stage-B"))
        evaluated |= stage_b_set

        # Stage B2: Dedicated minSize sweep around top config (measures accuracy vs. speed)
        best_b = max(results, key=lambda r: (r["mean_iou"], r["recall_iou_50"]))
        stage_b2_set = {
            VJConfig(
                best_b["cascade"],
                best_b["preprocessing"],
                best_b["scale_factor"],
                best_b["min_neighbors"],
                ms,
                "largest",
            )
            for ms in min_sizes
        } - evaluated
        results.extend(_eval_batch(sorted(stage_b2_set, key=lambda x: x.min_size), "Stage-B2 (minSize)"))
        evaluated |= stage_b2_set

        # Stage C: Compare highest_weight vs. largest selection on top 15 configs
        results.sort(key=lambda r: (r["mean_iou"], r["recall_iou_50"]), reverse=True)
        stage_c_cfgs = [
            VJConfig(
                cascade=r["cascade"],
                preprocessing=r["preprocessing"],
                scale_factor=r["scale_factor"],
                min_neighbors=r["min_neighbors"],
                min_size=r["min_size"],
                selection="highest_weight",
            )
            for r in results[:15]
        ]
        results.extend(_eval_batch(stage_c_cfgs, "Stage-C (highest_weight)"))
    finally:
        cv2.setNumThreads(prev_threads)

    results.sort(key=lambda r: (r["mean_iou"], r["recall_iou_50"]), reverse=True)
    return results


# ---------------------------------------------------------------------------
# Plotting utilities (report-ready figures)
# ---------------------------------------------------------------------------


def plot_hyperparameter_sensitivity(grid_results: List[dict], out_path: Path) -> None:
    """Plot 2x2 hyperparameter sensitivity curves from training grid search."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=180)
    plt.rcParams.update({"font.size": 10})

    # Find best overall config to anchor 1D slices
    best = grid_results[0]
    best_c = best["cascade"]
    best_pp = best["preprocessing"]
    best_sf = best["scale_factor"]
    best_mn = best["min_neighbors"]
    best_ms = best["min_size"]

    # Panel 1: Cascade x Preprocessing (at best sf, mn, ms=200)
    ax = axes[0, 0]
    cascades_short = [
        ("haarcascade_frontalface_default.xml", "default"),
        ("haarcascade_frontalface_alt.xml", "alt"),
        ("haarcascade_frontalface_alt2.xml", "alt2"),
        ("haarcascade_frontalface_alt_tree.xml", "alt_tree"),
    ]
    pps = ["none", "equalize_hist", "clahe"]
    x_pos = np.arange(len(cascades_short))
    bar_w = 0.25
    colors = ["#2b5c8f", "#d97724", "#2e8b57"]
    for i, pp in enumerate(pps):
        vals = []
        for cname, _ in cascades_short:
            matches = [
                r["mean_iou"]
                for r in grid_results
                if r["cascade"] == cname
                and r["preprocessing"] == pp
                and r["selection"] == "largest"
            ]
            vals.append(max(matches) if matches else 0.0)
        ax.bar(x_pos + (i - 1) * bar_w, vals, width=bar_w, label=pp, color=colors[i], alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s for _, s in cascades_short])
    ax.set_ylabel("Best Train Mean IoU")
    ax.set_title("(a) Cascade Variant & Preprocessing")
    ax.set_ylim(0.35, 0.78)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Preproc", fontsize=8.5, title_fontsize=8.5)

    # Panel 2: scaleFactor sensitivity (across the 3 main cascades at minSize=200)
    ax = axes[0, 1]
    slice_ms = 200
    for (cname, label), col in zip(cascades_short[:3], ["#2b5c8f", "#d97724", "#2e8b57"]):
        pts = sorted(
            [
                (r["scale_factor"], r["mean_iou"])
                for r in grid_results
                if r["cascade"] == cname
                and r["preprocessing"] == best_pp
                and r["min_neighbors"] == best_mn
                and r["min_size"] == slice_ms
                and r["selection"] == "largest"
            ]
        )
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="o", linewidth=2, label=label, color=col)
    ax.set_xlabel("scaleFactor")
    ax.set_ylabel("Train Mean IoU")
    ax.set_title(f"(b) Effect of scaleFactor (minNeighbors={best_mn}, minSize={slice_ms})")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # Panel 3: minNeighbors sensitivity (at minSize=200)
    ax = axes[1, 0]
    for (cname, label), col in zip(cascades_short[:3], ["#2b5c8f", "#d97724", "#2e8b57"]):
        pts = sorted(
            [
                (r["min_neighbors"], r["mean_iou"])
                for r in grid_results
                if r["cascade"] == cname
                and r["preprocessing"] == best_pp
                and r["scale_factor"] == best_sf
                and r["min_size"] == slice_ms
                and r["selection"] == "largest"
            ]
        )
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, marker="s", linewidth=2, label=label, color=col)
    ax.set_xlabel("minNeighbors")
    ax.set_ylabel("Train Mean IoU")
    ax.set_title(f"(c) Effect of minNeighbors (scaleFactor={best_sf}, minSize={slice_ms})")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # Panel 4: minSize sensitivity (Mean IoU vs Inference Time)
    ax = axes[1, 1]
    pts_ms = sorted(
        [
            (r["min_size"], r["mean_iou"], r["avg_time_ms"])
            for r in grid_results
            if r["cascade"] == best_c
            and r["preprocessing"] == best_pp
            and r["scale_factor"] == best_sf
            and r["min_neighbors"] == best_mn
            and r["selection"] == "largest"
        ]
    )
    if pts_ms:
        xs, ys_iou, ys_ms = zip(*pts_ms)
        l1 = ax.plot(xs, ys_iou, marker="o", linewidth=2.2, color="#2b5c8f", label="Train Mean IoU")
        ax.set_xlabel("minSize (pixels)")
        ax.set_ylabel("Train Mean IoU", color="#2b5c8f")
        ax.tick_params(axis="y", labelcolor="#2b5c8f")
        ax.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax.twinx()
        l2 = ax2.plot(
            xs, ys_ms, marker="^", linestyle="--", linewidth=2.0, color="#c0392b", label="Avg Time (ms/img)"
        )
        ax2.set_ylabel("Avg Time per Image (ms)", color="#c0392b")
        ax2.tick_params(axis="y", labelcolor="#c0392b")
        lines = l1 + l2
        ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=8.5)
    ax.set_title(f"(d) Accuracy vs. Speed over minSize ({best_c.replace('haarcascade_frontalface_', '').replace('.xml', '')})")

    fig.suptitle("Viola-Jones Hyperparameter Optimization on CelebA-HQ-small (Train Split)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_iou_distributions(
    series: Dict[str, Sequence[float]],
    out_path: Path,
) -> None:
    """Plot histogram and cumulative distribution (ECDF) of Test-set IoU."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    colors = ["#7f8c8d", "#2b5c8f", "#d97724", "#2e8b57"]

    bins = np.linspace(0.0, 1.0, 31)
    for (label, vals), col in zip(series.items(), colors):
        arr = np.asarray(vals, dtype=np.float64)
        axes[0].hist(arr, bins=bins, alpha=0.38, label=f"{label} (μ={arr.mean():.3f})", color=col, edgecolor=col)
        sorted_v = np.sort(arr)
        # Survival curve: fraction of images with IoU >= threshold
        thresholds = np.linspace(0.0, 1.0, 201)
        recall = [(arr >= t).mean() * 100.0 for t in thresholds]
        axes[1].plot(thresholds, recall, linewidth=2.2, label=f"{label} (μ={arr.mean():.3f})", color=col)

    axes[0].axvline(0.5, color="black", linestyle=":", linewidth=1.2, label="IoU = 0.50")
    axes[0].axvline(0.75, color="#c0392b", linestyle="--", linewidth=1.2, label="Square-box ceiling (~0.75)")
    axes[0].set_xlabel("Intersection over Union (IoU)")
    axes[0].set_ylabel("Number of Test Images")
    axes[0].set_title("(a) Test-Set IoU Distribution")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8, loc="upper left")

    axes[1].axvline(0.5, color="black", linestyle=":", linewidth=1.2)
    axes[1].axvline(0.7, color="#555555", linestyle=":", linewidth=1.0)
    axes[1].set_xlabel("IoU Threshold τ")
    axes[1].set_ylabel("Images with IoU ≥ τ (%)")
    axes[1].set_title("(b) Localization Recall vs. IoU Threshold (Test)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 102.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8, loc="lower left")

    fig.suptitle("Viola-Jones Face Detection Evaluation on Held-Out Test Split", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_detection_examples(
    test_records: List[dict],
    img_dir: Path,
    out_path: Path,
) -> None:
    """Visualize representative Test-set detections: successes, fallbacks, and failures."""
    primary_ok = sorted(
        [r for r in test_records if r["source"] == "primary_frontal" and r["cal_iou"] >= 0.85],
        key=lambda r: r["cal_iou"],
        reverse=True,
    )
    fallback_ok = sorted(
        [r for r in test_records if r["source"] in ("secondary_frontal", "profile_fallback")],
        key=lambda r: r["cal_iou"],
        reverse=True,
    )
    hard_cases = sorted(test_records, key=lambda r: r["cal_iou"])

    chosen: List[Tuple[dict, str]] = []
    for r in primary_ok[:3]:
        chosen.append((r, "Primary Frontal (High IoU)"))
    for r in fallback_ok[:3]:
        tag = "Secondary Frontal" if r["source"] == "secondary_frontal" else "Profile Fallback"
        chosen.append((r, f"Recovered: {tag}"))
    for r in hard_cases[:3]:
        tag = "Missed" if r["raw_box"] is None else "Low IoU / Hard Pose"
        chosen.append((r, tag))

    # Deduplicate by idx while keeping up to 9 panels
    seen = set()
    unique_chosen = []
    for item in chosen:
        if item[0]["idx"] not in seen:
            seen.add(item[0]["idx"])
            unique_chosen.append(item)
    unique_chosen = unique_chosen[:9]

    ncols = 3
    nrows = int(np.ceil(len(unique_chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.8 * nrows), dpi=160)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (rec, category) in zip(axes_flat, unique_chosen):
        im_bgr = cv2.imread(str(img_dir / f"{rec['idx']}.jpg"))
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(im_rgb)

        # Ground truth (Green)
        gx, gy, gw, gh = rec["gt_box"]
        ax.add_patch(
            plt.Rectangle((gx, gy), gw, gh, fill=False, edgecolor="#00e676", linewidth=2.4, label="Ground Truth")
        )
        # Raw VJ box (Red dashed)
        if rec["raw_box"] is not None:
            rx, ry, rw, rh = rec["raw_box"]
            ax.add_patch(
                plt.Rectangle(
                    (rx, ry), rw, rh, fill=False, edgecolor="#ff3d00", linewidth=2.0, linestyle="--", label="Raw VJ"
                )
            )
        # Calibrated VJ box (Cyan solid)
        if rec["cal_box"] is not None:
            cx, cy, cw, ch = rec["cal_box"]
            ax.add_patch(
                plt.Rectangle(
                    (cx, cy), cw, ch, fill=False, edgecolor="#00b0ff", linewidth=2.2, label="Calibrated VJ"
                )
            )

        ax.set_title(
            f"idx={rec['idx']} | {category}\nRaw IoU={rec['raw_iou']:.2f}, Cal IoU={rec['cal_iou']:.2f}",
            fontsize=8.8,
        )
        ax.axis("off")

    for ax in axes_flat[len(unique_chosen) :]:
        ax.axis("off")

    handles = [
        plt.Line2D([0], [0], color="#00e676", lw=2.5, label="Ground Truth"),
        plt.Line2D([0], [0], color="#ff3d00", lw=2.2, ls="--", label="Raw Viola-Jones (Square)"),
        plt.Line2D([0], [0], color="#00b0ff", lw=2.2, label="Calibrated Viola-Jones"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("Qualitative Test-Set Face Detection Examples", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline execution
# ---------------------------------------------------------------------------


def main() -> None:
    cascade_dir = resolve_haarcascades_dir()
    out_dir = Path("results/detection")
    plot_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using Haar cascades from: {cascade_dir}")
    train_samples, test_samples, ds_stats = load_celeba_dataset()
    print("Dataset summary:", json.dumps(ds_stats, indent=2))

    print("Preloading train & test grayscale variants...")
    train_variants = preload_grayscale_variants(train_samples)
    test_variants = preload_grayscale_variants(test_samples)

    # 1. Baseline: OpenCV standard default (frontalface_default, sf=1.1, mn=3, minSize=30)
    baseline_cfg = VJConfig(
        cascade="haarcascade_frontalface_default.xml",
        preprocessing="none",
        scale_factor=1.10,
        min_neighbors=3,
        min_size=30,
        selection="largest",
    )
    base_train_m, _, _ = evaluate_single_config(baseline_cfg, train_samples, train_variants, cascade_dir)
    base_test_m, _, base_test_ious = evaluate_single_config(
        baseline_cfg, test_samples, test_variants, cascade_dir
    )
    print(
        f"\n[Baseline default (sf=1.1, mn=3, minSize=30)] "
        f"Train Mean IoU={base_train_m['mean_iou']:.4f} (Rec@0.5={base_train_m['recall_iou_50']*100:.2f}%, {base_train_m['avg_time_ms']:.1f}ms) | "
        f"Test Mean IoU={base_test_m['mean_iou']:.4f} (Rec@0.5={base_test_m['recall_iou_50']*100:.2f}%, {base_test_m['avg_time_ms']:.1f}ms)"
    )

    # 2. Systematic hyperparameter search on TRAIN split only
    grid_results = run_train_grid_search(train_samples, train_variants, cascade_dir)

    grid_csv = out_dir / "grid_search_train.csv"
    fieldnames = list(grid_results[0].keys())
    with grid_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grid_results)
    print(f"Saved full training grid search ({len(grid_results)} configs) to {grid_csv}")

    print("\nTop 10 single-cascade configurations on TRAIN split:")
    for rank, r in enumerate(grid_results[:10], start=1):
        cname = r["cascade"].replace("haarcascade_frontalface_", "").replace(".xml", "")
        print(
            f"  #{rank:2d} | {cname:8s} | pp={r['preprocessing']:13s} | sf={r['scale_factor']:.2f} | "
            f"mn={r['min_neighbors']:2d} | ms={r['min_size']:3d} | sel={r['selection']:14s} | "
            f"MeanIoU={r['mean_iou']:.4f} | Det={r['detection_rate']*100:5.2f}% | "
            f"Rec@0.5={r['recall_iou_50']*100:5.2f}% | {r['avg_time_ms']:.2f}ms"
        )

    # Best single-cascade config from TRAIN
    best_row = grid_results[0]
    best_single_cfg = VJConfig(
        cascade=best_row["cascade"],
        preprocessing=best_row["preprocessing"],
        scale_factor=best_row["scale_factor"],
        min_neighbors=best_row["min_neighbors"],
        min_size=best_row["min_size"],
        selection=best_row["selection"],
    )
    opt_train_m, _, _ = evaluate_single_config(best_single_cfg, train_samples, train_variants, cascade_dir)
    opt_test_m, _, opt_test_ious = evaluate_single_config(
        best_single_cfg, test_samples, test_variants, cascade_dir
    )
    print(
        f"\n[Optimized Single-Cascade VJ] "
        f"Train Mean IoU={opt_train_m['mean_iou']:.4f} (Rec@0.5={opt_train_m['recall_iou_50']*100:.2f}%) | "
        f"Test Mean IoU={opt_test_m['mean_iou']:.4f} (Rec@0.5={opt_test_m['recall_iou_50']*100:.2f}%)"
    )

    # 3. Multi-cascade fallback (choose best complementary frontal cascade from train results + profile)
    alt_candidates = [
        r for r in grid_results if r["cascade"] != best_single_cfg.cascade and "tree" not in r["cascade"]
    ]
    sec_row = alt_candidates[0]
    secondary_cfg = VJConfig(
        cascade=sec_row["cascade"],
        preprocessing=sec_row["preprocessing"],
        scale_factor=sec_row["scale_factor"],
        min_neighbors=max(2, sec_row["min_neighbors"] - 1),
        min_size=sec_row["min_size"],
        selection=sec_row["selection"],
    )
    # Optimize profile fallback minNeighbors strictly on train missed cases
    best_profile_cfg = None
    best_fb_train_iou = -1.0
    for prof_pp in ("none", "clahe"):
        for prof_mn in (2, 3, 5):
            cand_prof = VJConfig(
                cascade="haarcascade_profileface.xml",
                preprocessing=prof_pp,
                scale_factor=1.05,
                min_neighbors=prof_mn,
                min_size=200,
                selection="largest",
            )
            det_tmp = EnhancedViolaJonesDetector(
                primary_cfg=best_single_cfg,
                secondary_cfg=secondary_cfg,
                profile_cfg=cand_prof,
                cascade_dir=cascade_dir,
            )
            m_raw, _, _ = det_tmp.evaluate(train_samples, train_variants["none"])
            if m_raw["mean_iou"] > best_fb_train_iou:
                best_fb_train_iou = m_raw["mean_iou"]
                best_profile_cfg = cand_prof

    enhanced_detector = EnhancedViolaJonesDetector(
        primary_cfg=best_single_cfg,
        secondary_cfg=secondary_cfg,
        profile_cfg=best_profile_cfg,
        cascade_dir=cascade_dir,
    )
    # Fit bounding-box geometry calibration strictly on TRAIN split
    fitted_cal = enhanced_detector.fit_calibration(train_samples, train_variants["none"])
    print("\nFitted training-only bounding-box calibration:")
    for src, cal in fitted_cal.items():
        print(f"  {src:18s}: dx={cal.dx:+.4f}, dy={cal.dy:+.4f}, rw={cal.rw:.4f}, rh={cal.rh:.4f}")

    fb_raw_train_m, fb_cal_train_m, train_records = enhanced_detector.evaluate(
        train_samples, train_variants["none"]
    )
    fb_raw_test_m, fb_cal_test_m, test_records = enhanced_detector.evaluate(
        test_samples, test_variants["none"]
    )

    print(
        f"\n[Multi-Cascade Fallback VJ (Raw Square)] "
        f"Train Mean IoU={fb_raw_train_m['mean_iou']:.4f} (Det={fb_raw_train_m['detection_rate']*100:.2f}%, Rec@0.5={fb_raw_train_m['recall_iou_50']*100:.2f}%) | "
        f"Test Mean IoU={fb_raw_test_m['mean_iou']:.4f} (Det={fb_raw_test_m['detection_rate']*100:.2f}%, Rec@0.5={fb_raw_test_m['recall_iou_50']*100:.2f}%)"
    )
    print(
        f"[Multi-Cascade + Train-Calibrated VJ]    "
        f"Train Mean IoU={fb_cal_train_m['mean_iou']:.4f} (Rec@0.5={fb_cal_train_m['recall_iou_50']*100:.2f}%, Rec@0.7={fb_cal_train_m['recall_iou_70']*100:.2f}%, Rec@0.8={fb_cal_train_m['recall_iou_80']*100:.2f}%) | "
        f"Test Mean IoU={fb_cal_test_m['mean_iou']:.4f} (Rec@0.5={fb_cal_test_m['recall_iou_50']*100:.2f}%, Rec@0.7={fb_cal_test_m['recall_iou_70']*100:.2f}%, Rec@0.8={fb_cal_test_m['recall_iou_80']*100:.2f}%)"
    )

    # Also evaluate single-cascade + train-only calibration for a clean ablation
    single_cal_det = EnhancedViolaJonesDetector(
        primary_cfg=best_single_cfg,
        secondary_cfg=None,
        profile_cfg=None,
        cascade_dir=cascade_dir,
    )
    single_cal_det.fit_calibration(train_samples, train_variants["none"])
    _, sc_cal_train_m, _ = single_cal_det.evaluate(train_samples, train_variants["none"])
    _, sc_cal_test_m, _ = single_cal_det.evaluate(test_samples, test_variants["none"])

    # Source breakdown on train & test
    def _source_counts(recs: List[dict]) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for r in recs:
            counts[r["source"]] += 1
        return dict(counts)

    # Save detected boxes CSV (both splits) for Part 3 recognition pipeline
    boxes_csv = out_dir / "detected_boxes.csv"
    with boxes_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "idx",
                "identity",
                "split",
                "gt_x",
                "gt_y",
                "gt_w",
                "gt_h",
                "raw_x",
                "raw_y",
                "raw_w",
                "raw_h",
                "raw_iou",
                "cal_x",
                "cal_y",
                "cal_w",
                "cal_h",
                "cal_iou",
                "source",
            ]
        )
        for rec in train_records + test_records:
            gx, gy, gw, gh = rec["gt_box"]
            rx, ry, rw, rh = rec["raw_box"] if rec["raw_box"] is not None else (-1, -1, -1, -1)
            cx, cy, cw, ch = rec["cal_box"] if rec["cal_box"] is not None else (-1, -1, -1, -1)
            writer.writerow(
                [
                    rec["idx"],
                    rec["identity"],
                    rec["split"],
                    gx,
                    gy,
                    gw,
                    gh,
                    rx,
                    ry,
                    rw,
                    rh,
                    f"{rec['raw_iou']:.6f}",
                    cx,
                    cy,
                    cw,
                    ch,
                    f"{rec['cal_iou']:.6f}",
                    rec["source"],
                ]
            )
    print(f"\nSaved per-image detections for Parts 2-3 to {boxes_csv}")

    # Save summary JSON
    summary = {
        "dataset": ds_stats,
        "configs": {
            "baseline": asdict(baseline_cfg),
            "optimized_single": asdict(best_single_cfg),
            "fallback_secondary": asdict(secondary_cfg),
            "fallback_profile": asdict(best_profile_cfg) if best_profile_cfg else None,
        },
        "calibration_fitted_on_train": {k: asdict(v) for k, v in fitted_cal.items()},
        "source_breakdown": {
            "train": _source_counts(train_records),
            "test": _source_counts(test_records),
        },
        "metrics": {
            "baseline_default": {"train": base_train_m, "test": base_test_m},
            "optimized_single_raw": {"train": opt_train_m, "test": opt_test_m},
            "optimized_single_calibrated": {"train": sc_cal_train_m, "test": sc_cal_test_m},
            "multicascade_fallback_raw": {"train": fb_raw_train_m, "test": fb_raw_test_m},
            "multicascade_fallback_calibrated": {"train": fb_cal_train_m, "test": fb_cal_test_m},
        },
    }
    summary_path = out_dir / "detection_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary metrics to {summary_path}")

    # Generate plots
    plot_hyperparameter_sensitivity(grid_results, plot_dir / "hyperparameter_sensitivity.png")
    plot_iou_distributions(
        {
            "Baseline Default": base_test_ious,
            "Optimized Single VJ": opt_test_ious,
            "Multi-Cascade VJ (Raw)": [r["raw_iou"] for r in test_records],
            "Multi-Cascade + Calibrated": [r["cal_iou"] for r in test_records],
        },
        plot_dir / "iou_distribution.png",
    )
    plot_detection_examples(test_records, Path("data/CelebA-HQ-small"), plot_dir / "detection_examples.png")
    print(f"Saved plots to {plot_dir}/")


if __name__ == "__main__":
    main()
