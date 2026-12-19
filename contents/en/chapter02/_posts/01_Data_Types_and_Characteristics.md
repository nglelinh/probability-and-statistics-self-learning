---
layout: post
title: 02-01-00 Data Types and Characteristics
chapter: "02"
order: 1
lang: en
categories:
- chapter02
lesson_type: required
---

Every statistical analysis begins before the first formula is written: by identifying **what kind of object** each column represents. Averaging postal codes or encoding unordered cities as `1, 2, 3` inside a linear model silently injects fake arithmetic. This lesson classifies data into measurement scales and distinguishes cross-sectional, time-series, and panel structures.

## 1. Measurement Scales

| Scale | Order | Equal Differences | True Zero | Valid Summaries |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal** | No | No | No | Mode, frequency table |
| **Ordinal** | Yes | No | No | Mode, median, quantiles |
| **Interval** | Yes | Yes | No | Mean, SD, differences |
| **Ratio** | Yes | Yes | Yes | Mean, SD, ratios, CV |

- **Categorical (Qualitative):** Nominal and ordinal variables (e.g., blood type, Likert ratings).
- **Numerical (Quantitative):** Discrete counts (e.g., defects per batch) and continuous measurements (e.g., voltage, latency).

## 2. Dataset Structures

- **Cross-sectional:** Multiple units observed at one point in time.
- **Time-series:** One unit tracked sequentially over time (ordering and autocorrelation matter).
- **Panel (Longitudinal):** Multiple units tracked repeatedly over time.

## 3. Common Pitfalls

1. Treating ordinal codes (1–5 satisfaction) as equal-interval numbers without checking whether differences are genuinely uniform.
2. Shuffling time-series data during train/test splits, causing future-to-past data leakage.
3. Confusing missing-value mechanisms (MCAR, MAR, MNAR) with valid zeros.
