"""
멀티태스크 MLP 모델
  - 출력 A: 5등급 분류 (softmax)
  - 출력 B: 4개 항목 점수 예측 (regression)
"""

import torch
import torch.nn as nn
from config import INPUT_DIM, HIDDEN1, HIDDEN2, DROPOUT, NUM_CLASSES, NUM_RATINGS


class MultiTaskMLP(nn.Module):
    def __init__(self):
        super().__init__()

        # 공유 백본
        self.backbone = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN1, HIDDEN2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

        # 출력 A: 등급 분류 헤드
        self.head_cls = nn.Linear(HIDDEN2, NUM_CLASSES)

        # 출력 B: 항목별 점수 회귀 헤드
        self.head_reg = nn.Linear(HIDDEN2, NUM_RATINGS)

    def forward(self, x):
        h = self.backbone(x)
        logits = self.head_cls(h)   # (B, 5)
        scores = self.head_reg(h)   # (B, 4)
        return logits, scores
