"""
core/report.py
==============
MODULE 4+5 — Đánh giá mô hình và trực quan hóa kết quả

Hàm công khai:
  - evaluate_and_report(model, X_test, y_test, y_pred, y_prob)
      → (cm, fi, auc_score)
  - visualize(df, cm, fi, y_test, y_prob, save_path)
      → lưu file PNG 4 biểu đồ
"""

import matplotlib
matplotlib.use('Agg')  # Headless — không cần cửa sổ GUI
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve,
)

from core.dataset import FEATURE_COLUMNS

# ── Style biểu đồ ────────────────────────────────────────────────────────────
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor']   = '#f8f9fa'
plt.rcParams['axes.grid']        = True
plt.rcParams['grid.alpha']       = 0.3


# ─────────────────────────────────────────────────────────────────────────────
# Đánh giá & báo cáo
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_and_report(model, X_test, y_test, y_pred, y_prob):
    """
    Tính toán và in báo cáo đánh giá mô hình chi tiết.

    Chỉ số:
      - Accuracy, AUC-ROC
      - Confusion Matrix → FPR và FNR (2 chỉ số quan trọng nhất cho production)
      - Feature Importance (trung bình có trọng số RF + HGB)

    Returns:
        tuple(cm, fi_dataframe, auc_score)
    """
    accuracy  = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob)
    cm        = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 62)
    print("       BÁO CÁO ĐÁNH GIÁ MÔ HÌNH PHÁT HIỆN RANSOMWARE v2.0")
    print("=" * 62)
    print(f"\n  Accuracy  : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"  AUC-ROC   : {auc_score:.4f}")

    print("\n  [Báo cáo phân loại chi tiết]")
    print(classification_report(
        y_test, y_pred,
        target_names=['Tệp sạch', 'Ransomware'],
        digits=4
    ))

    tn, fp, fn, tp = cm.ravel()
    print(f"  [Ma trận nhầm lẫn]")
    print(f"    True Negative  (TN) = {tn:5d}  |  False Positive (FP) = {fp:5d}")
    print(f"    False Negative (FN) = {fn:5d}  |  True Positive  (TP) = {tp:5d}")
    print(f"\n    False Positive Rate = {fp / (fp + tn):.4f}  (Báo động giả — file hợp lệ bị cáo buộc)")
    print(f"    False Negative Rate = {fn / (fn + tp):.4f}  (Bỏ sót ransomware — nguy hiểm!)")

    # Feature importance: trung bình có trọng số RF(1.0) + HGB(1.5)
    try:
        imp_rf  = model.named_estimators_['rf'].feature_importances_
        imp_hgb = model.named_estimators_['hgb'].feature_importances_
        importances = (1.0 * imp_rf + 1.5 * imp_hgb) / 2.5
    except AttributeError:
        importances = getattr(model, 'feature_importances_',
                              np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS))

    fi = pd.DataFrame({
        'feature':    FEATURE_COLUMNS,
        'importance': importances,
    }).sort_values('importance', ascending=False)

    v3_feats = {'chi_square_score', 'byte_autocorrelation',
                'monte_carlo_pi_err', 'header_body_contrast'}
    v2_feats = {'high_entropy_ratio', 'null_block_ratio',
                'bimodal_score', 'entropy_spread', 'is_compressed_format'}

    print(f"\n  [Tầm quan trọng đặc trưng — {len(FEATURE_COLUMNS)} features]")
    for _, row in fi.iterrows():
        bar = '█' * int(row['importance'] * 60)
        if row['feature'] in v3_feats:
            tag = " ★ v3.0"
        elif row['feature'] in v2_feats:
            tag = " ★ v2.0"
        else:
            tag = ""
        print(f"    {row['feature']:26s}: {row['importance']:.4f}  {bar}{tag}")

    return cm, fi, auc_score


# ─────────────────────────────────────────────────────────────────────────────
# Trực quan hóa
# ─────────────────────────────────────────────────────────────────────────────

def visualize(df: pd.DataFrame, cm, fi: pd.DataFrame,
              y_test, y_prob,
              save_path: str = 'ransomware_detection_results.png'):
    """
    Tạo bộ 4 biểu đồ trực quan hóa kết quả phân tích và lưu thành PNG.

    Biểu đồ 1: Histogram entropy — Tệp sạch vs Ransomware
    Biểu đồ 2: Confusion Matrix (heatmap)
    Biểu đồ 3: Feature Importance (19 đặc trưng, highlight v2.0/v3.0)
    Biểu đồ 4: Đường cong ROC
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ── Biểu đồ 1: Phân phối Entropy ─────────────────────────────────
    ax = axes[0, 0]
    clean_e  = df[df['label'] == 0]['entropy_mean']
    ransom_e = df[df['label'] == 1]['entropy_mean']
    ax.hist(clean_e,  bins=60, alpha=0.7, color='steelblue', label='Tệp sạch')
    ax.hist(ransom_e, bins=60, alpha=0.7, color='crimson',   label='Ransomware')
    ax.axvline(x=7.2, color='orange', linestyle='--', lw=2, label='Ngưỡng 7.2')
    ax.set_xlabel('Shannon Entropy (bits/byte)')
    ax.set_ylabel('Số lượng mẫu')
    ax.set_title('Phân phối Entropy: Tệp sạch vs Ransomware')
    ax.legend()

    # ── Biểu đồ 2: Confusion Matrix ──────────────────────────────────
    ax = axes[0, 1]
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=ax,
        xticklabels=['Tệp sạch', 'Ransomware'],
        yticklabels=['Tệp sạch', 'Ransomware'],
        linewidths=0.5
    )
    ax.set_xlabel('Dự đoán')
    ax.set_ylabel('Thực tế')
    ax.set_title('Ma trận Nhầm lẫn (Confusion Matrix)')

    # ── Biểu đồ 3: Feature Importance ────────────────────────────────
    ax = axes[1, 0]
    new_feats = {'high_entropy_ratio', 'null_block_ratio', 'bimodal_score', 'entropy_spread'}
    colors = ['#e74c3c' if f in new_feats else
              ('crimson' if i < 3 else 'steelblue')
              for i, f in enumerate(fi['feature'])]
    ax.barh(fi['feature'], fi['importance'], color=colors)
    ax.set_xlabel('Mức độ quan trọng')
    ax.set_title('Tầm quan trọng Đặc trưng (đỏ đậm = mới v2.0)')
    ax.invert_yaxis()

    # ── Biểu đồ 4: ROC Curve ─────────────────────────────────────────
    ax = axes[1, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, color='crimson', lw=2, label=f'ROC (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.08, color='crimson')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Đường cong ROC')
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n  [INFO] Đã lưu biểu đồ: {save_path}")
