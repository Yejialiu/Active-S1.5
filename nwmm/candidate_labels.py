"""Shared semantics for Mobi-pi candidate scores and rollout labels.

Mobi-pi stores negative sentinel values in ``sampled_scores``.  They are
failure reasons, not low continuous scores, and must never participate in a
softmax or a score-ranking loss.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np


SCORE_REASON_VALID = 0
SCORE_REASON_OBJECT_NOT_DETECTED = 1
SCORE_REASON_COLLISION = 2
SCORE_REASON_FOV = 3
SCORE_REASON_NONFINITE = 4

SCORE_REASON_NAMES = {
    SCORE_REASON_VALID: "valid",
    SCORE_REASON_OBJECT_NOT_DETECTED: "object_not_detected",
    SCORE_REASON_COLLISION: "collision",
    SCORE_REASON_FOV: "fov",
    SCORE_REASON_NONFINITE: "nonfinite",
}


def candidate_score_reasons(scores):
    """Return integer reason codes for a Mobi-pi score array."""
    values = np.asarray(scores, dtype=np.float32)
    reasons = np.full(values.shape, SCORE_REASON_VALID, dtype=np.int64)
    reasons[~np.isfinite(values)] = SCORE_REASON_NONFINITE
    reasons[np.isfinite(values) & np.isclose(values, -1.0)] = (
        SCORE_REASON_OBJECT_NOT_DETECTED
    )
    reasons[np.isfinite(values) & np.isclose(values, -2.0)] = (
        SCORE_REASON_COLLISION
    )
    reasons[np.isfinite(values) & np.isclose(values, -3.0)] = SCORE_REASON_FOV
    # Any other non-positive value is not a usable similarity score. Treat it
    # as nonfinite/unknown rather than silently ranking it as a valid sample.
    known_sentinel = np.isclose(values, -1.0) | np.isclose(values, -2.0) | np.isclose(values, -3.0)
    unknown_invalid = np.isfinite(values) & (values <= 0.0) & ~known_sentinel
    reasons[unknown_invalid] = SCORE_REASON_NONFINITE
    return reasons


def valid_candidate_mask(scores):
    return candidate_score_reasons(scores) == SCORE_REASON_VALID


def valid_score_order(scores, top_k=None):
    """Indices of valid candidates, sorted by descending continuous score."""
    values = np.asarray(scores, dtype=np.float32)
    indices = np.flatnonzero(valid_candidate_mask(values))
    indices = indices[np.argsort(values[indices], kind="stable")[::-1]]
    if top_k is not None:
        indices = indices[: int(top_k)]
    return indices.astype(np.int64)


def score_softmax_weights(scores, temperature=0.1):
    """Softmax over valid scores only; invalid entries receive zero weight."""
    values = np.asarray(scores, dtype=np.float32)
    mask = valid_candidate_mask(values)
    weights = np.zeros(values.shape, dtype=np.float32)
    if not np.any(mask):
        return weights
    temperature = max(float(temperature), 1e-6)
    logits = (values[mask] - np.max(values[mask])) / temperature
    valid_weights = np.exp(logits).astype(np.float32)
    valid_weights /= max(float(valid_weights.sum()), 1e-6)
    weights[mask] = valid_weights
    return weights


def infer_context_image(source_info):
    if not source_info:
        return None
    stem, _ = os.path.splitext(os.path.abspath(source_info))
    if stem.endswith("_info"):
        stem = stem[: -len("_info")]
    candidate = stem + "_local_realtime.png"
    return candidate if os.path.exists(candidate) else None


@dataclass(frozen=True)
class RolloutCandidateLabel:
    pose: np.ndarray
    source_score: float
    source_valid: float
    source_reason: int
    num_trials: int
    num_nav_success: int
    num_success: int
    context_image: str
    context_pose: np.ndarray | None
    group_id: str


def _resolve_source_info(label_data, label_path):
    source_info = label_data.get("source_info")
    if source_info:
        return source_info
    pose_file = label_data.get("pose_file")
    if pose_file and not os.path.isabs(pose_file):
        pose_file = os.path.join(os.path.dirname(label_path), pose_file)
    if pose_file and os.path.exists(pose_file):
        with open(pose_file, "r") as f:
            return json.load(f).get("source_info")
    return None


def load_rollout_candidate_labels(label_path):
    """Load the current fixed-pose summary format into normalized records."""
    with open(label_path, "r") as f:
        data = json.load(f)
    source_info = _resolve_source_info(data, label_path)
    context_image = data.get("context_image") or infer_context_image(source_info)
    if not context_image:
        raise ValueError(
            f"Could not locate context image for {label_path}; add top-level "
            "`context_image` or a pose_file/source_info reference."
        )
    context_pose = data.get("context_pose")
    if context_pose is None and source_info and os.path.exists(source_info):
        with np.load(source_info, allow_pickle=True) as info:
            if "world_mobi_context_pose" in info:
                context_pose = np.asarray(info["world_mobi_context_pose"], dtype=np.float32)
    if context_pose is not None:
        context_pose = np.asarray(context_pose, dtype=np.float32)

    rows = data.get("summary")
    if rows is None:
        raise ValueError(f"{label_path} has no `summary` candidate labels.")
    labels = []
    for row in rows:
        score = float(row.get("source_score", np.nan))
        reason = int(candidate_score_reasons(np.asarray([score]))[0])
        trials = int(row.get("num_trials", 0))
        successes = int(row.get("num_success", round(float(row.get("success_rate", 0.0)) * trials)))
        nav_successes = int(row.get("nav_success_trials", row.get("num_nav_success", trials)))
        labels.append(
            RolloutCandidateLabel(
                pose=np.asarray(row["pose"], dtype=np.float32),
                source_score=score,
                source_valid=float(reason == SCORE_REASON_VALID),
                source_reason=reason,
                num_trials=trials,
                num_nav_success=nav_successes,
                num_success=successes,
                context_image=os.path.abspath(context_image),
                context_pose=context_pose,
                group_id=str(data.get("group_id", os.path.abspath(label_path))),
            )
        )
    return labels
