"""
JSON 파일 로딩 → 특징 벡터 + 라벨 추출 → PyTorch Dataset
"""

import os
import json
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

from config import (
    TRAIN_DIR, VAL_DIR, GRADE_FOLDER_MAP, LEVEL_MAP,
    RATING_KEYS, ACOUSTIC_DIM, LEXICAL_DIM, SYNTACTIC_DIM, USE_SYNTACTIC
)


# ── 고정 키 순서 (파일마다 동일 순서 보장) ───────────────────────────────────
ACOUSTIC_KEYS = [
    "F0semitoneFrom27.5Hz_sma3nz_amean",
    "F0semitoneFrom27.5Hz_sma3nz_meanFallingSlope",
    "F0semitoneFrom27.5Hz_sma3nz_meanRisingSlope",
    "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2",
    "F0semitoneFrom27.5Hz_sma3nz_percentile20.0",
    "F0semitoneFrom27.5Hz_sma3nz_percentile50.0",
    "F0semitoneFrom27.5Hz_sma3nz_percentile80.0",
    "F0semitoneFrom27.5Hz_sma3nz_stddevFallingSlope",
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "F0semitoneFrom27.5Hz_sma3nz_stddevRisingSlope",
    "F1amplitudeLogRelF0_sma3nz_amean",
    "F1amplitudeLogRelF0_sma3nz_stddevNorm",
    "F1bandwidth_sma3nz_amean",
    "F1bandwidth_sma3nz_stddevNorm",
    "F1frequency_sma3nz_amean",
    "F1frequency_sma3nz_stddevNorm",
    "F2amplitudeLogRelF0_sma3nz_amean",
    "F2amplitudeLogRelF0_sma3nz_stddevNorm",
    "F2bandwidth_sma3nz_amean",
    "F2bandwidth_sma3nz_stddevNorm",
    "F2frequency_sma3nz_amean",
    "F2frequency_sma3nz_stddevNorm",
    "F3amplitudeLogRelF0_sma3nz_amean",
    "F3amplitudeLogRelF0_sma3nz_stddevNorm",
    "F3bandwidth_sma3nz_amean",
    "F3bandwidth_sma3nz_stddevNorm",
    "F3frequency_sma3nz_amean",
    "F3frequency_sma3nz_stddevNorm",
    "HNRdBACF_sma3nz_amean",
    "HNRdBACF_sma3nz_stddevNorm",
    "MeanUnvoicedSegmentLength",
    "MeanVoicedSegmentLengthSec",
    "StddevUnvoicedSegmentLength",
    "StddevVoicedSegmentLengthSec",
    "VoicedSegmentsPerSec",
    "alphaRatioUV_sma3nz_amean",
    "alphaRatioV_sma3nz_amean",
    "alphaRatioV_sma3nz_stddevNorm",
    "equivalentSoundLevel_dBp",
    "hammarbergIndexUV_sma3nz_amean",
    "hammarbergIndexV_sma3nz_amean",
    "hammarbergIndexV_sma3nz_stddevNorm",
    "jitterLocal_sma3nz_amean",
    "jitterLocal_sma3nz_stddevNorm",
    "logRelF0-H1-A3_sma3nz_amean",
    "logRelF0-H1-A3_sma3nz_stddevNorm",
    "logRelF0-H1-H2_sma3nz_amean",
    "logRelF0-H1-H2_sma3nz_stddevNorm",
    "loudnessPeaksPerSec",
    "loudness_sma3_amean",
    "loudness_sma3_meanFallingSlope",
    "loudness_sma3_meanRisingSlope",
    "loudness_sma3_pctlrange0-2",
    "loudness_sma3_percentile20.0",
    "loudness_sma3_percentile50.0",
    "loudness_sma3_percentile80.0",
    "loudness_sma3_stddevFallingSlope",
    "loudness_sma3_stddevNorm",
    "loudness_sma3_stddevRisingSlope",
    "mfcc1V_sma3nz_amean",
    "mfcc1V_sma3nz_stddevNorm",
    "mfcc1_sma3_amean",
    "mfcc1_sma3_stddevNorm",
    "mfcc2V_sma3nz_amean",
    "mfcc2V_sma3nz_stddevNorm",
    "mfcc2_sma3_amean",
    "mfcc2_sma3_stddevNorm",
    "mfcc3V_sma3nz_amean",
    "mfcc3V_sma3nz_stddevNorm",
    "mfcc3_sma3_amean",
    "mfcc3_sma3_stddevNorm",
    "mfcc4V_sma3nz_amean",
    "mfcc4V_sma3nz_stddevNorm",
    "mfcc4_sma3_amean",
    "mfcc4_sma3_stddevNorm",
    "shimmerLocaldB_sma3nz_amean",
    "shimmerLocaldB_sma3nz_stddevNorm",
    "slopeUV0-500_sma3nz_amean",
    "slopeUV500-1500_sma3nz_amean",
    "slopeV0-500_sma3nz_amean",
    "slopeV0-500_sma3nz_stddevNorm",
    "slopeV500-1500_sma3nz_amean",
    "slopeV500-1500_sma3nz_stddevNorm",
    "spectralFluxUV_sma3nz_amean",
    "spectralFluxV_sma3nz_amean",
    "spectralFluxV_sma3nz_stddevNorm",
    "spectralFlux_sma3_amean",
    "spectralFlux_sma3_stddevNorm",
]

LEXICAL_KEYS = [
    "wordtypes", "swordtypes", "lextypes", "slextypes",
    "wordtokens", "swordtokens", "lextokens", "slextokens",
    "ld", "ls1", "ls2", "vs1", "vs2", "cvs1",
    "ndw", "ndwz", "ndwerz", "ndwesz",
    "ttr", "msttr", "cttr", "rttr", "logttr", "uber",
    "lv", "vv1", "svv1", "cvv1", "vv2", "nv",
    "adjv", "advv", "modv",
]

SYNTACTIC_KEYS = [
    "wordtypes", "swordtypes", "lextypes", "slextypes",
    "wordtokens", "swordtokens", "lextokens", "slextokens",
    "ld", "ls1", "ls2", "vs1", "vs2", "cvs1",
    "ndw", "ndwz", "ndwerz", "ndwesz",
    "ttr", "msttr", "cttr", "rttr", "logttr",
]

assert len(ACOUSTIC_KEYS)  == ACOUSTIC_DIM
assert len(LEXICAL_KEYS)   == LEXICAL_DIM
assert len(SYNTACTIC_KEYS) == SYNTACTIC_DIM


def _safe_float(val, default=0.0):
    """문자열 → float 변환, 실패 시 default 반환."""
    try:
        v = float(val)
        if not np.isfinite(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _extract_features(data: dict) -> np.ndarray:
    """JSON dict → 1D numpy feature vector."""
    acoustic  = [_safe_float(data["acoustic_feature"].get(k))  for k in ACOUSTIC_KEYS]
    lexical   = [_safe_float(data["lexical_feature"].get(k))   for k in LEXICAL_KEYS]
    vec = acoustic + lexical
    if USE_SYNTACTIC:
        syntactic = [_safe_float(data["syntactic_feature"].get(k)) for k in SYNTACTIC_KEYS]
        vec += syntactic
    return np.array(vec, dtype=np.float32)


def _extract_ratings(data: dict) -> np.ndarray:
    """JSON dict → 4개 항목 점수 (float32)."""
    ratings = []
    for key in RATING_KEYS:
        val = data.get("rating", {}).get(key, {}).get("rater_final", 0.0)
        ratings.append(_safe_float(val))
    return np.array(ratings, dtype=np.float32)


def _get_grade_label(data: dict, folder_grade: str) -> int:
    """speaker.level.final 우선 사용, 없으면 폴더명 기반 등급 사용."""
    level_str = data.get("speaker", {}).get("level", {}).get("final", folder_grade)
    return LEVEL_MAP.get(level_str, LEVEL_MAP[folder_grade])


def load_samples(base_dir: str) -> list[dict]:
    """
    base_dir 하위 모든 JSON 파일 로딩 → 샘플 리스트 반환.
    각 샘플: {"features": np.array, "label": int, "ratings": np.array, "speaker_id": str}
    """
    samples = []
    for folder_name, grade_str in GRADE_FOLDER_MAP.items():
        grade_dir = os.path.join(base_dir, folder_name)
        if not os.path.isdir(grade_dir):
            continue
        json_files = glob.glob(os.path.join(grade_dir, "**", "*.json"), recursive=True)
        for fpath in json_files:
            try:
                with open(fpath, encoding="utf-8") as f:
                    data = json.load(f)
                features  = _extract_features(data)
                ratings   = _extract_ratings(data)
                label     = _get_grade_label(data, grade_str)
                speaker_id = data.get("speaker", {}).get("id", "unknown")
                samples.append({
                    "features":   features,
                    "label":      label,
                    "ratings":    ratings,
                    "speaker_id": speaker_id,
                })
            except Exception as e:
                print(f"[WARN] 파일 파싱 실패: {fpath} → {e}")
    return samples


class EnglishSpeakingDataset(Dataset):
    def __init__(self, samples: list[dict], mean: np.ndarray = None, std: np.ndarray = None):
        """
        samples : load_samples() 반환값
        mean/std: 정규화 파라미터 (None 이면 자동 계산 — train 전용)
        """
        features = np.stack([s["features"] for s in samples])  # (N, D)

        if mean is None:
            self.mean = features.mean(axis=0)
            self.std  = features.std(axis=0) + 1e-8
        else:
            self.mean = mean
            self.std  = std

        features = (features - self.mean) / self.std

        self.X        = torch.tensor(features,                               dtype=torch.float32)
        self.y_cls    = torch.tensor([s["label"]   for s in samples],       dtype=torch.long)
        self.y_reg    = torch.tensor(np.stack([s["ratings"] for s in samples]), dtype=torch.float32)
        self.speaker_ids = [s["speaker_id"] for s in samples]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_cls[idx], self.y_reg[idx]

    def get_labels(self) -> np.ndarray:
        return self.y_cls.numpy()
