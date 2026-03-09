import os

# ── 데이터 경로 ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.join(os.path.dirname(__file__), "..", "01-1.정식개방데이터")
TRAIN_DIR  = os.path.join(BASE_DIR, "Training",   "02.라벨링데이터", "TL")
VAL_DIR    = os.path.join(BASE_DIR, "Validation",  "02.라벨링데이터", "VL")
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "checkpoints")

# ── 등급 매핑 ────────────────────────────────────────────────────────────────
LEVEL_MAP   = {"IG": 0, "TL": 1, "TM": 2, "TH": 3, "NA": 4}
GRADE_NAMES = ["Ignite", "TalentedLow", "TalentedMid", "TalentedHigh", "Native"]

# 등급 폴더명 → 레이블
GRADE_FOLDER_MAP = {
    "1.Iginite":      "IG",
    "2.TalentedLow":  "TL",
    "3.TalentedMid":  "TM",
    "4.TalentedHigh": "TH",
    "5.Native":       "NA",
}

# ── 평가 항목 ────────────────────────────────────────────────────────────────
RATING_KEYS = ["Task_Completion", "Delivery", "Accuracy", "Appropriateness"]

# ── 특징 차원 ────────────────────────────────────────────────────────────────
ACOUSTIC_DIM  = 88
LEXICAL_DIM   = 33
SYNTACTIC_DIM = 23
USE_SYNTACTIC = False                         # True 로 바꾸면 syntactic 포함
INPUT_DIM     = ACOUSTIC_DIM + LEXICAL_DIM + (SYNTACTIC_DIM if USE_SYNTACTIC else 0)

# ── 모델 하이퍼파라미터 ──────────────────────────────────────────────────────
HIDDEN1      = 256
HIDDEN2      = 128
DROPOUT      = 0.3
NUM_CLASSES  = 5
NUM_RATINGS  = 4

# ── 학습 하이퍼파라미터 ──────────────────────────────────────────────────────
BATCH_SIZE   = 64
LR           = 1e-3
EPOCHS       = 50
ALPHA        = 1.0   # 분류 손실 가중치
BETA         = 1.0   # 회귀 손실 가중치
SEED         = 42
