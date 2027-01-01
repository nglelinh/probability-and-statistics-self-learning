window.EXPLORE_SCENES = {};
(function () {
  const K = window.ExploreKit;

  window.EXPLORE_SCENES["overview"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Probability & Statistics \u2014 From Axioms to Inference" : "X\u00e1c su\u1ea5t & Th\u1ed1ng k\u00ea \u2014 T\u1eeb Ti\u00ean \u0111\u1ec1 \u0111\u1ebfn Suy di\u1ec5n", L === "en" ? "Click each pillar (\u2197) to explore formulas and simulations" : "B\u1ea5m t\u1eebng tr\u1ee5 c\u1ed9t (\u2197) \u0111\u1ec3 kh\u00e1m ph\u00e1 c\u00f4ng th\u1ee9c v\u00e0 m\u00f4 ph\u1ecfng");
    const c1 = K.card(svg, 42, 102, 274, 466, {
      accent: "#10b981",
      badge: L === "en" ? "PILLAR 1 \u00b7 FOUNDATIONS" : "TR\u1ee4 C\u1ed8T 1 \u00b7 N\u1ec0N T\u1ea2NG",
      title: L === "en" ? "Probability & Random Variables" : "X\u00e1c su\u1ea5t & Bi\u1ebfn ng\u1eabu nhi\u00ean",
      sub: "Axioms \u00b7 Bayes \u00b7 E[X], Var(X)",
      formula: "P(A|B) = P(B|A)P(A) / P(B)",
      targetId: "rv-axioms", go: go
    });
    K.block(svg, "venn-sets", 66, 212, 104, 92, { label: "Sample Space", targetId: "rv-axioms", go: go });
    K.block(svg, "bayes-update", 188, 212, 104, 92, { label: "Conditional", targetId: "rv-axioms", go: go });
    K.block(svg, "monte-carlo", 94, 344, 170, 108, { label: "Simulation", targetId: "rv-axioms", go: go });
    K.mathPill(svg, 179, 498, 224, "Var(X) = E[X\u00b2] - (E[X])\u00b2", { accent: "#10b981" });
    const c2 = K.card(svg, 343, 102, 274, 466, {
      accent: "#2563eb",
      badge: L === "en" ? "PILLAR 2 \u00b7 DISTRIBUTIONS" : "TR\u1ee4 C\u1ed8T 2 \u00b7 PH\u00c2N PH\u1ed0I",
      title: L === "en" ? "Distributions & Limit Theorems" : "Ph\u00e2n ph\u1ed1i & \u0110\u1ecbnh l\u00fd gi\u1edbi h\u1ea1n",
      sub: "Normal \u00b7 Poisson \u00b7 Maxwell",
      formula: "f(x) = (1/\u221a(2\u03c0)\u03c3) e^{-(x-\u03bc)\u00b2/2\u03c3\u00b2}",
      targetId: "distributions-clt", go: go
    });
    K.block(svg, "bell-curve", 367, 212, 104, 92, { label: "Gaussian", targetId: "distributions-clt", go: go });
    K.block(svg, "box-plot", 489, 212, 104, 92, { label: "Quantiles", targetId: "distributions-clt", go: go });
    K.block(svg, "entropy-kl", 395, 344, 170, 108, { label: "Entropy / KL", targetId: "distributions-clt", go: go });
    K.mathPill(svg, 480, 498, 224, "CLT: \u221an(X\u0304 - \u03bc)/\u03c3 \u2192 N(0,1)", { accent: "#2563eb" });
    const c3 = K.card(svg, 644, 102, 274, 466, {
      accent: "#7c3aed",
      badge: L === "en" ? "PILLAR 3 \u00b7 INFERENCE" : "TR\u1ee4 C\u1ed8T 3 \u00b7 SUY DI\u1ec4N",
      title: L === "en" ? "Testing, MLE & Regression" : "Ki\u1ec3m \u0111\u1ecbnh, MLE & H\u1ed3i quy",
      sub: "CI \u00b7 p-value \u00b7 t-test \u00b7 OLS",
      formula: "\u03b8\u0302_MLE = argmax \u2211 log p(x\u1d62|\u03b8)",
      targetId: "inference-tests", go: go
    });
    K.block(svg, "hypothesis-test", 668, 212, 104, 92, { label: "t-test / p-val", targetId: "inference-tests", go: go });
    K.block(svg, "regression-fit", 790, 212, 104, 92, { label: "Regression", targetId: "inference-tests", go: go });
    K.block(svg, "confusion-matrix", 696, 344, 170, 108, { label: "Confusion Mat", targetId: "inference-tests", go: go });
    K.mathPill(svg, 781, 498, 224, "Type I (\u03b1) vs Type II (\u03b2)", { accent: "#7c3aed" });
    K.connector(svg, [[316, 330], [343, 330]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[617, 330], [644, 330]], { arrow: true, flow: true, color: "#2563eb" });
    const steps = [
      {
            "ch": "01",
            "title": {
                  "vi": "Biến ngẫu nhiên",
                  "en": "Random Variables"
            },
            "desc": {
                  "vi": "Ánh xạ biến cố sang số thực với kỳ vọng $E[X]$ và phương sai $\\mathrm{Var}(X)$.",
                  "en": "Maps outcomes to real numbers with mean $E[X]$ and variance $\\mathrm{Var}(X)$."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "Phân phối & CLT",
                  "en": "Distributions & CLT"
            },
            "desc": {
                  "vi": "Tổng nhiều biến độc lập hội tụ về đường cong hình chuông Gauss.",
                  "en": "Sums of i.i.d. variables converge to the Gaussian bell curve."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "Suy diễn",
                  "en": "Inference"
            },
            "desc": {
                  "vi": "Ước lượng tham số MLE, khoảng tin cậy 95% và kiểm định giả thuyết.",
                  "en": "Estimates parameters with MLE, 95% CIs, and hypothesis tests."
            }
      }
];
    const groups = [c1, c2, c3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["rv-axioms"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Probability & Random Variables" : "X\u00e1c su\u1ea5t & Bi\u1ebfn ng\u1eabu nhi\u00ean", L === "en" ? "Sample space, conditional probability, and Monte Carlo" : "Kh\u00f4ng gian m\u1eabu, x\u00e1c su\u1ea5t c\u00f3 \u0111i\u1ec1u ki\u1ec7n v\u00e0 m\u00f4 ph\u1ecfng Monte Carlo");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "Sample Space" : "Kh\u00f4ng gian m\u1eabu",
      sub: "Bi\u1ebfn c\u1ed1 & Venn",
      formula: "P(\u03a9) = 1"
    });
    K.block(svg, "venn-sets", 102, 256, 140, 118, { label: "Events" });
    K.mathPill(svg, 172, 428, 208, "Kolmogorov axioms", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "Conditional" : "X\u00e1c su\u1ea5t \u0111i\u1ec1u ki\u1ec7n",
      sub: "Quy t\u1eafc Bayes",
      formula: "P(A\u2229B)=P(A|B)P(B)"
    });
    K.block(svg, "bayes-update", 410, 256, 140, 118, { label: "Bayes Rule" });
    K.mathPill(svg, 480, 428, 208, "Update beliefs", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "Monte Carlo" : "Monte Carlo",
      sub: "Lu\u1eadt s\u1ed1 l\u1edbn",
      formula: "X\u0304\u2099 \u2192 E[X]"
    });
    K.block(svg, "monte-carlo", 718, 256, 140, 118, { label: "Sampling" });
    K.mathPill(svg, 788, 428, 208, "Law of Large Nums", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "Law of Large Numbers: X\u0304\u2099 \u2192 \u03bc as n \u2192 \u221e", { accent: "#10b981" });
    const steps = [
      {
            "ch": "01",
            "title": {
                  "vi": "Biến cố",
                  "en": "Events"
            },
            "desc": {
                  "vi": "Xác định tập kết quả $\\Omega$ và gán độ đo xác suất cộng tính.",
                  "en": "Defines $\\Omega$ and assigns an additive probability measure."
            }
      },
      {
            "ch": "01",
            "title": {
                  "vi": "Điều kiện",
                  "en": "Conditioning"
            },
            "desc": {
                  "vi": "Thu hẹp không gian mẫu về phần đã xảy ra $B$.",
                  "en": "Restricts the sample space to observed event $B$."
            }
      },
      {
            "ch": "01",
            "title": {
                  "vi": "Mô phỏng",
                  "en": "Simulation"
            },
            "desc": {
                  "vi": "Tần suất thực nghiệm hội tụ về xác suất lý thuyết khi $n \\to \\infty$.",
                  "en": "Empirical frequencies converge to true probabilities as $n \\to \\infty$."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["distributions-clt"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Distributions & Limit Theorems" : "Ph\u00e2n ph\u1ed1i & \u0110\u1ecbnh l\u00fd gi\u1edbi h\u1ea1n", L === "en" ? "Discrete/continuous families and convergence to normality" : "H\u1ecd ph\u00e2n ph\u1ed1i r\u1eddi r\u1ea1c/li\u00ean t\u1ee5c v\u00e0 s\u1ef1 h\u1ed9i t\u1ee5 v\u1ec1 ph\u00e2n ph\u1ed1i chu\u1ea9n");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "PMF / PDF & CDF" : "PMF / PDF & CDF",
      sub: "Di\u1ec7n t\u00edch = x\u00e1c su\u1ea5t",
      formula: "F(x) = P(X \u2264 x)"
    });
    K.block(svg, "bell-curve", 102, 256, 140, 118, { label: "Density" });
    K.mathPill(svg, 172, 428, 208, "\u222b f(x)dx = 1", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "Quantiles" : "T\u1ee9 ph\u00e2n v\u1ecb & \u0110\u1ed9 l\u1ec7ch",
      sub: "Median, IQR, Skew",
      formula: "IQR = Q\u2083 - Q\u2081"
    });
    K.block(svg, "box-plot", 410, 256, 140, 118, { label: "Boxplot" });
    K.mathPill(svg, 480, 428, 208, "Outlier detection", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "Entropy & KL" : "Entropy & KL",
      sub: "Kho\u1ea3ng c\u00e1ch th\u00f4ng tin",
      formula: "D_KL(P\u2016Q) \u2265 0"
    });
    K.block(svg, "entropy-kl", 718, 256, 140, 118, { label: "KL Div" });
    K.mathPill(svg, 788, 428, 208, "Information gain", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "68% \u2013 95% \u2013 99.7% empirical rule", { accent: "#2563eb" });
    const steps = [
      {
            "ch": "02",
            "title": {
                  "vi": "Hàm mật độ",
                  "en": "Density"
            },
            "desc": {
                  "vi": "Xác suất rơi vào đoạn $[a,b]$ bằng tích phân diện tích dưới đường cong PDF.",
                  "en": "Interval probability equals the integral under the PDF."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "Phân vị",
                  "en": "Quantiles"
            },
            "desc": {
                  "vi": "Boxplot tóm tắt nhanh trung vị, độ trải IQR và điểm ngoại lai.",
                  "en": "Boxplots summarize median, spread (IQR), and outliers."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "Thông tin",
                  "en": "Information"
            },
            "desc": {
                  "vi": "Phân kỳ KL đo lượng thông tin mất đi khi xấp xỉ $P$ bằng $Q$.",
                  "en": "KL divergence measures information lost when approximating $P$ with $Q$."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["inference-tests"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Testing, MLE & Regression" : "Ki\u1ec3m \u0111\u1ecbnh, MLE & H\u1ed3i quy", L === "en" ? "Parameter estimation, hypothesis testing, and evaluation" : "\u01af\u1edbc l\u01b0\u1ee3ng tham s\u1ed1, ki\u1ec3m \u0111\u1ecbnh gi\u1ea3 thuy\u1ebft v\u00e0 \u0111\u00e1nh gi\u00e1 m\u00f4 h\u00ecnh");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "MLE Estimation" : "\u01af\u1edbc l\u01b0\u1ee3ng MLE",
      sub: "T\u1ed1i \u0111a log-likelihood",
      formula: "\u2207 log L(\u03b8) = 0"
    });
    K.block(svg, "regression-fit", 102, 256, 140, 118, { label: "MLE / OLS" });
    K.mathPill(svg, 172, 428, 208, "Best fit \u03b8\u0302", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "Hypothesis Test" : "Ki\u1ec3m \u0111\u1ecbnh H\u2080 / H\u2081",
      sub: "t-test, \u03c7\u00b2, ANOVA",
      formula: "p < \u03b1 \u21d2 reject H\u2080"
    });
    K.block(svg, "hypothesis-test", 410, 256, 140, 118, { label: "t-test" });
    K.mathPill(svg, 480, 428, 208, "\u03b1 = 0.05", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "Error Matrix" : "Ma tr\u1eadn nh\u1ea7m l\u1eabn",
      sub: "Precision / Recall",
      formula: "F1 = 2PR/(P+R)"
    });
    K.block(svg, "confusion-matrix", 718, 256, 140, 118, { label: "Errors" });
    K.mathPill(svg, 788, 428, 208, "Type I / Type II", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "CI 95%: x\u0304 \u00b1 t* \u00b7 s/\u221an", { accent: "#7c3aed" });
    const steps = [
      {
            "ch": "03",
            "title": {
                  "vi": "Ước lượng",
                  "en": "Estimation"
            },
            "desc": {
                  "vi": "Chọn tham số $\\hat{\\theta}$ tối đa hóa khả năng sinh ra dữ liệu quan sát.",
                  "en": "Selects $\\hat{\\theta}$ maximizing observed data likelihood."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "Kiểm định",
                  "en": "Testing"
            },
            "desc": {
                  "vi": "Tính giá trị kiểm định và $p$-value so với ngưỡng ý nghĩa $\\alpha$.",
                  "en": "Compares test statistic and $p$-value against threshold $\\alpha$."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "Đánh đổi sai số",
                  "en": "Error Tradeoff"
            },
            "desc": {
                  "vi": "Cân bằng giữa báo động giả ($\\alpha$) và bỏ sót ($\\beta$) qua ma trận nhầm lẫn.",
                  "en": "Balances false positives ($\\alpha$) and false negatives ($\\beta$)."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.CourseExplorer.init({
    storageKey: "prob-explore-lang",
    brand: { vi: "Kh\u00e1m ph\u00e1 X\u00e1c su\u1ea5t & Th\u1ed1ng k\u00ea", en: "Probability & Stats Explorer" },
    docTitle: { vi: "Kh\u00e1m ph\u00e1 X\u00e1c su\u1ea5t & Th\u1ed1ng k\u00ea \u2014 Interactive Explorer", en: "Probability & Statistics Explorer \u2014 Interactive Concept Map" },
    rootId: "overview"
  });
})();
