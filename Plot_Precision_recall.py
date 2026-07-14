import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
from scipy.stats import ks_2samp

# ============================
# Example Data (Replace this)
# ============================

# True labels (0 = Normal, 1 = Disease)
y_true = np.random.randint(0, 2, 500)

# Predicted probabilities for 5 methods
predictions = {
    "BFGO-GC-CSA-AXAI": np.random.rand(500),
    "BMO-GC-CSA-AXAI": np.random.rand(500),
    "MOA-GC-CSA-AXAI": np.random.rand(500),
    "POA-GC-CSA-AXAI": np.random.rand(500),
    "RATPO-GC-CSA-AXAI": np.random.rand(500) * 0.6 + 0.4  # slightly better model
}

# ============================
# 1. Precision-Recall Curves
# ============================

plt.figure()

for name, y_scores in predictions.items():
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    plt.plot(recall, precision, label=f"{name} (AUC={pr_auc:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.grid()
plt.savefig('Precision-Recall Curve.png')
plt.show()

# ============================
# 2. KS Curve (Manual Plot)
# ============================

plt.figure()

for name, y_scores in predictions.items():
    # Separate positive and negative scores
    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    # Sort scores
    data_all = np.sort(np.concatenate([pos_scores, neg_scores]))

    # CDFs
    cdf_pos = np.searchsorted(np.sort(pos_scores), data_all, side='right') / len(pos_scores)
    cdf_neg = np.searchsorted(np.sort(neg_scores), data_all, side='right') / len(neg_scores)

    # KS Statistic
    ks_stat = np.max(np.abs(cdf_pos - cdf_neg))

    # Plot KS curve
    plt.plot(data_all, cdf_pos - cdf_neg, label=f"{name} (KS={ks_stat:.2f})")

plt.xlabel("Threshold")
plt.ylabel("CDF Difference")
plt.title("KS Curve Comparison")
plt.legend()
plt.grid()
plt.savefig('KS Curve.png')

plt.show()

# ============================
# 3. KS Statistic Table
# ============================

print("\nKS Statistics:")
for name, y_scores in predictions.items():
    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    ks_stat, p_value = ks_2samp(pos_scores, neg_scores)
    print(f"{name}: KS = {ks_stat:.4f}, p-value = {p_value:.4f}")