"""
학습 스크립트
실행: python train.py
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score

from config import (
    TRAIN_DIR, VAL_DIR, MODEL_DIR,
    BATCH_SIZE, LR, EPOCHS, ALPHA, BETA, SEED,
    NUM_CLASSES, RATING_KEYS, GRADE_NAMES,
)
from dataset import load_samples, EnglishSpeakingDataset
from model import MultiTaskMLP


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, cls_criterion, reg_criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    all_scores, all_targets = [], []

    with torch.no_grad():
        for X, y_cls, y_reg in loader:
            X, y_cls, y_reg = X.to(device), y_cls.to(device), y_reg.to(device)
            logits, scores = model(X)

            loss = ALPHA * cls_criterion(logits, y_cls) + BETA * reg_criterion(scores, y_reg)
            total_loss += loss.item() * len(X)

            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_cls.cpu().numpy())
            all_scores.append(scores.cpu().numpy())
            all_targets.append(y_reg.cpu().numpy())

    n = len(all_labels)
    avg_loss = total_loss / n
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    accuracy  = accuracy_score(all_labels, all_preds)

    all_scores  = np.concatenate(all_scores,  axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    mse_per_item = ((all_scores - all_targets) ** 2).mean(axis=0)

    return avg_loss, macro_f1, accuracy, mse_per_item


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── 데이터 로딩 ──────────────────────────────────────────────────────────
    print("Training 데이터 로딩 중...")
    train_samples = load_samples(TRAIN_DIR)
    print(f"  → {len(train_samples)}개 샘플 로드 완료")

    print("Validation 데이터 로딩 중...")
    val_samples = load_samples(VAL_DIR)
    print(f"  → {len(val_samples)}개 샘플 로드 완료")

    # 등급 분포 출력
    from collections import Counter
    train_dist = Counter(s["label"] for s in train_samples)
    print("\n[Train 등급 분포]")
    for k in sorted(train_dist):
        print(f"  {GRADE_NAMES[k]} (등급 {k+1}): {train_dist[k]}개")

    # ── Dataset / DataLoader ─────────────────────────────────────────────────
    train_dataset = EnglishSpeakingDataset(train_samples)
    val_dataset   = EnglishSpeakingDataset(val_samples,
                                           mean=train_dataset.mean,
                                           std=train_dataset.std)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 클래스 불균형 처리 ───────────────────────────────────────────────────
    train_labels = train_dataset.get_labels()
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_labels,
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"\n[Class Weights] {np.round(class_weights, 3)}")

    # ── 모델 / 손실함수 / 옵티마이저 ────────────────────────────────────────
    model        = MultiTaskMLP().to(device)
    cls_criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    reg_criterion = nn.MSELoss()
    optimizer    = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler    = torch.optim.lr_scheduler.ReduceLROnPlateau(
                       optimizer, mode="max", factor=0.5, patience=5)

    print(f"\n모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    print(f"학습 시작 (Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, LR: {LR})\n")
    print("-" * 70)

    best_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for X, y_cls, y_reg in train_loader:
            X, y_cls, y_reg = X.to(device), y_cls.to(device), y_reg.to(device)
            optimizer.zero_grad()
            logits, scores = model(X)
            loss = ALPHA * cls_criterion(logits, y_cls) + BETA * reg_criterion(scores, y_reg)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(X)

        train_loss = total_loss / len(train_dataset)

        # ── Validation ───────────────────────────────────────────────────────
        val_loss, val_f1, val_acc, val_mse = evaluate(
            model, val_loader, cls_criterion, reg_criterion, device
        )
        scheduler.step(val_f1)

        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val F1(Macro): {val_f1:.4f} | "
              f"Val Acc: {val_acc:.4f}")

        # 항목별 MSE는 10 에포크마다 출력
        if epoch % 10 == 0:
            print(f"         [Rating MSE]", end=" ")
            for name, mse in zip(RATING_KEYS, val_mse):
                print(f"{name}: {mse:.4f}", end="  ")
            print()

        # ── 모델 저장 ─────────────────────────────────────────────────────────
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = os.path.join(MODEL_DIR, "best_model.pt")
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_f1":     val_f1,
                "val_acc":    val_acc,
                "mean":       train_dataset.mean,
                "std":        train_dataset.std,
            }, save_path)
            print(f"         ★ Best model saved (F1={val_f1:.4f})")

    print("-" * 70)
    print(f"\n학습 완료. Best Val Macro F1: {best_f1:.4f}")
    print(f"모델 저장 위치: {os.path.join(MODEL_DIR, 'best_model.pt')}")


if __name__ == "__main__":
    main()
