"""Deterministic transforms and metrics for A validation."""

from __future__ import annotations

import os
import random
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_transform(training: bool, resolution: int = 224) -> Callable:
    steps: list[Callable] = [
        transforms.Resize((resolution, resolution), interpolation=InterpolationMode.BILINEAR, antialias=True)
    ]
    if training:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.02),
            ]
        )
    steps.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(steps)


def metrics_from_arrays(labels: np.ndarray, predictions: np.ndarray, loaded_probability: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1], zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_precision": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "empty_precision": float(precision[0]),
        "empty_recall": float(recall[0]),
        "empty_f1": float(f1[0]),
        "empty_support": int(support[0]),
        "loaded_precision": float(precision[1]),
        "loaded_recall": float(recall[1]),
        "loaded_f1": float(f1[1]),
        "loaded_support": int(support[1]),
        "confusion_empty_empty": int(matrix[0, 0]),
        "confusion_empty_loaded": int(matrix[0, 1]),
        "confusion_loaded_empty": int(matrix[1, 0]),
        "confusion_loaded_loaded": int(matrix[1, 1]),
        "roc_auc_loaded_positive": float(roc_auc_score(labels, loaded_probability)),
        "pr_auc_loaded_positive": float(average_precision_score(labels, loaded_probability)),
    }


@torch.inference_mode()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[dict, list[dict], int, int, int]:
    model.eval()
    losses: list[float] = []
    rows: list[dict] = []
    nonfinite_losses = nonfinite_logits = nonfinite_probabilities = 0
    for images, labels, image_ids in loader:
        images = images.to(device, non_blocking=True)
        labels_device = labels.to(device, non_blocking=True)
        logits = model(images)
        nonfinite_logits += int((~torch.isfinite(logits)).sum().item())
        loss = criterion(logits, labels_device)
        nonfinite_losses += int(not torch.isfinite(loss))
        losses.append(float(loss.item()))
        probabilities = torch.softmax(logits, dim=1)
        nonfinite_probabilities += int((~torch.isfinite(probabilities)).sum().item())
        predictions = logits.argmax(dim=1)
        logits_cpu = logits.detach().cpu().numpy()
        probabilities_cpu = probabilities.detach().cpu().numpy()
        predictions_cpu = predictions.detach().cpu().numpy()
        labels_cpu = labels.numpy()
        for index, image_id in enumerate(image_ids):
            rows.append(
                {
                    "image_id": image_id,
                    "true_index": int(labels_cpu[index]),
                    "true_label": "loaded" if labels_cpu[index] == 1 else "empty",
                    "predicted_index": int(predictions_cpu[index]),
                    "predicted_label": "loaded" if predictions_cpu[index] == 1 else "empty",
                    "probability_empty": float(probabilities_cpu[index, 0]),
                    "probability_loaded": float(probabilities_cpu[index, 1]),
                    "logit_empty": float(logits_cpu[index, 0]),
                    "logit_loaded": float(logits_cpu[index, 1]),
                }
            )
    labels_array = np.asarray([row["true_index"] for row in rows], dtype=np.int64)
    predictions_array = np.asarray([row["predicted_index"] for row in rows], dtype=np.int64)
    loaded_probability = np.asarray([row["probability_loaded"] for row in rows], dtype=np.float64)
    metrics = metrics_from_arrays(labels_array, predictions_array, loaded_probability)
    metrics["loss"] = float(np.mean(losses))
    metrics["batches"] = len(losses)
    return metrics, rows, nonfinite_losses, nonfinite_logits, nonfinite_probabilities
