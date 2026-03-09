"""
학습된 모델 상세 평가 스크립트
실행: python evaluate.py
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, accuracy_score, confusion_matrix, classification_report
)
from scipy.stats import pearsonr

from config import (
    VAL_DIR, MODEL_DIR, BATCH_SIZE,
    RATING_KEYS, GRADE_NAMES, NUM_CLASSES,
)
from dataset import load_samples, EnglishSpeakingDataset
from model import MultiTaskMLP


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 체크포인트 로드 ──────────────────────────────────────────────────────
    ckpt_path = os.path.join(MODEL_DIR, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"체크포인트가 없습니다: {ckpt_path}")
        print("먼저 train.py 를 실행하세요.")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = MultiTaskMLP().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"모델 로드 완료 (epoch {ckpt['epoch']}, Val F1={ckpt['val_f1']:.4f})")

    # ── Validation 데이터 준비 ────────────────────────────────────────────────
    val_samples = load_samples(VAL_DIR)
    val_dataset = EnglishSpeakingDataset(val_samples,
                                         mean=ckpt["mean"],
                                         std=ckpt["std"])
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ── 추론 ─────────────────────────────────────────────────────────────────
    all_preds, all_labels = [], []
    all_scores, all_targets = [], []

    with torch.no_grad():
        for X, y_cls, y_reg in val_loader:
            X = X.to(device)
            logits, scores = model(X)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y_cls.numpy())
            all_scores.append(scores.cpu().numpy())
            all_targets.append(y_reg.numpy())

    all_scores  = np.concatenate(all_scores,  axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    # ── 분류 평가 ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("■ 등급 분류 평가")
    print("=" * 60)
    print(f"Accuracy     : {accuracy_score(all_labels, all_preds):.4f}")
    print(f"Macro F1     : {f1_score(all_labels, all_preds, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1  : {f1_score(all_labels, all_preds, average='weighted', zero_division=0):.4f}")

    print("\n[Classification Report]")
    print(classification_report(
        all_labels, all_preds,
        target_names=GRADE_NAMES,
        zero_division=0
    ))

    print("[Confusion Matrix]")
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))
    header = f"{'':12s}" + "  ".join(f"{n[:6]:>6s}" for n in GRADE_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"{GRADE_NAMES[i][:12]:12s}" + "  ".join(f"{v:6d}" for v in row))

    # ── 회귀 평가 ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("■ 항목별 점수 예측 평가")
    print("=" * 60)
    print(f"{'항목':<20} {'MSE':>8} {'Pearson r':>12}")
    print("-" * 42)
    for i, key in enumerate(RATING_KEYS):
        mse = np.mean((all_scores[:, i] - all_targets[:, i]) ** 2)
        r, p = pearsonr(all_scores[:, i], all_targets[:, i])
        print(f"{key:<20} {mse:8.4f} {r:12.4f}")

    overall_mse = np.mean((all_scores - all_targets) ** 2)
    print("-" * 42)
    print(f"{'Overall':20} {overall_mse:8.4f}")


if __name__ == "__main__":
    main()
