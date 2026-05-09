"""
core/model.py
=============
MODULE 3 — Huấn luyện, lưu và nạp mô hình Ensemble

Hàm công khai:
  - train_model(df)           → (model, X_test, y_test, y_pred, y_prob)
  - save_model(model, path)   → None
  - load_model(path)          → model | None

Mô hình: VotingClassifier(RF + HistGBM, soft, weights=[1.0, 1.5])
"""

import os

import pandas as pd
import joblib
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.model_selection import train_test_split, cross_val_score

from core.dataset import FEATURE_COLUMNS

# ── Hằng số ──────────────────────────────────────────────────────────────────
MODEL_PATH = 'data/ransomware_model.pkl'


# ─────────────────────────────────────────────────────────────────────────────
# Huấn luyện
# ─────────────────────────────────────────────────────────────────────────────

def train_model(df: pd.DataFrame):
    """
    Huấn luyện Ensemble Model (RF + HistGBM) phát hiện ransomware.

    Kiến trúc:
      - RandomForestClassifier (200 cây, max_depth=14) : ổn định ở vùng rõ ràng
      - HistGradientBoostingClassifier (300 iter)       : mạnh ở biên mờ
        (compressed vs ransomware khi entropy gần nhau)
      - VotingClassifier soft, weights=[1.0, 1.5]      : trung bình xác suất

    Args:
        df : Tập dữ liệu có đủ FEATURE_COLUMNS + 'label'.
    Returns:
        tuple(model, X_test, y_test, y_pred, y_prob)
    """
    X = df[FEATURE_COLUMNS]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    n_feats = len(FEATURE_COLUMNS)
    print(f"\n[BƯỚC 2] Huấn luyện Ensemble (RF + HistGBM) — {n_feats} đặc trưng...")
    print(f"  Tập huấn luyện : {len(X_train):,} mẫu")
    print(f"  Tập kiểm tra   : {len(X_test):,} mẫu")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )

    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=8,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=0.1,
        random_state=42,
    )

    model = VotingClassifier(
        estimators=[('rf', rf), ('hgb', hgb)],
        voting='soft',
        weights=[1.0, 1.5],
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  Cross-val Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return model, X_test, y_test, y_pred, y_prob


# ─────────────────────────────────────────────────────────────────────────────
# Lưu / nạp model
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, model_path: str = MODEL_PATH):
    """Lưu mô hình đã huấn luyện xuống file .pkl."""
    joblib.dump(model, model_path)
    print(f"  [MODEL] Saved model to '{model_path}'")


def load_model(model_path: str = MODEL_PATH):
    """Tải mô hình đã huấn luyện từ file .pkl nếu tồn tại."""
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print(f"  [MODEL] Loaded model from '{model_path}'")
        return model
    return None
