---
layout: post
title: 03-01-00 Fundamentals of Probability
chapter: "03"
order: 1
lang: en
categories:
- chapter03
lesson_type: required
---

Probability provides a rigorous framework for quantifying uncertainty, updating beliefs under new evidence, and avoiding intuition traps such as survivorship bias and sampling bias.

## 1. Kolmogorov Axioms

Let $$\Omega$$ be a sample space and $$\mathcal{F}$$ a $$\sigma$$-algebra of events. A probability measure $$P: \mathcal{F} \to [0,1]$$ satisfies:
1. **Non-negativity:** $$P(A) \ge 0$$ for every event $$A \in \mathcal{F}$$.
2. **Normalization:** $$P(\Omega) = 1$$.
3. **Countable Additivity:** For pairwise disjoint events $$A_1, A_2, \ldots$$, $$P\left(\bigcup_{i=1}^\infty A_i\right) = \sum_{i=1}^\infty P(A_i)$$.

## 2. Core Rules

- **Complement:** $$P(A^c) = 1 - P(A)$$.
- **Addition Rule:** $$P(A \cup B) = P(A) + P(B) - P(A \cap B)$$.
- **Conditional Probability (requires $$P(B) > 0$$):**
  $$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$
- **Independence:** $$A$$ and $$B$$ are independent iff $$P(A \cap B) = P(A)P(B)$$. Do **not** confuse independence with mutual exclusivity ($$A \cap B = \emptyset$$): two positive-probability disjoint events are strictly *dependent*.

## 3. Bayes' Theorem & Base-Rate Neglect

For a hypothesis $$A$$ and evidence $$B$$ with $$P(B) > 0$$:
$$P(A \mid B) = \frac{P(B \mid A)P(A)}{P(B \mid A)P(A) + P(B \mid A^c)P(A^c)}.$$

**Rare-disease example:** Suppose prevalence is $$P(D) = 0.01$$, test **sensitivity** is $$P(+ \mid D) = 0.99$$, and false-positive rate is $$P(+ \mid D^c) = 0.05$$ (**specificity** $= 0.95$).
- Overall **accuracy** is $$0.99(0.01) + 0.95(0.99) = 95.04\%$$ (not 99%!).
- Posterior probability (PPV) is:
  $$P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} = \frac{1}{6} \approx 16.67\%.$$

## 4. Sampling Bias

Large sample size cannot cure systematic selection bias (e.g., the 1936 *Literary Digest* poll with 2.4 million biased responses predicted Landon over Roosevelt, while the actual election favored Roosevelt by a wide margin).
