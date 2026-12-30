---
layout: post
title: 07-07-00 Logistic Regression Extensions — Multiclass and Calibration
chapter: "07"
order: 7
lang: en
categories:
- chapter07
lesson_type: optional
---

Binary logistic regression extends naturally to $$K$$ classes via **Softmax (Multinomial) Regression**:
$$P(Y = k \mid \mathbf{x}) = \frac{e^{\mathbf{x}^T\boldsymbol{\beta}_k}}{\sum_{j=1}^K e^{\mathbf{x}^T\boldsymbol{\beta}_j}}.$$

## Practical Considerations

1. **Threshold tuning:** The default cutoff $0.5$ maximizes accuracy only under symmetric misclassification costs; tune thresholds using precision–recall or ROC curves for imbalanced classes.
2. **Probability calibration:** Evaluate predicted probabilities using log-loss, Brier score, and reliability diagrams—not accuracy alone.
3. **Class imbalance:** Weighting losses (`class_weight='balanced'`) adjusts decision boundaries but shifts raw predicted probabilities unless recalibrated.
