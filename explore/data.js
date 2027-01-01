window.EXPLORE_CHAPTERS = {
  "01": {
    "vi": "Xác suất & Biến ngẫu nhiên",
    "en": "Probability & Random Variables"
  },
  "02": {
    "vi": "Phân phối & Định lý giới hạn",
    "en": "Distributions & Limit Theorems"
  },
  "03": {
    "vi": "Suy diễn thống kê & Kiểm định",
    "en": "Inference & Hypothesis Testing"
  }
};

window.EXPLORE_NODES = {
  "overview": {
    "id": "overview",
    "level": 1,
    "parent": null,
    "scene": "overview",
    "children": [
      "rv-axioms",
      "distributions-clt",
      "inference-tests"
    ],
    "rel": [],
    "chapters": [
      "01",
      "02",
      "03"
    ],
    "title": {
      "vi": "Bản đồ Xác suất & Thống kê",
      "en": "Probability & Statistics Map"
    },
    "lead": {
      "vi": "Kết nối tiên đề xác suất, biến ngẫu nhiên, các phân phối kinh điển và kiểm định giả thuyết thống kê.",
      "en": "Connects probability axioms, random variables, classic distributions, and hypothesis testing."
    },
    "what": {
      "vi": "Xác suất mô hình hóa sự bất định từ dưới lên (mô hình → dữ liệu); Thống kê suy diễn ngược lại (dữ liệu → tham số).",
      "en": "Probability models uncertainty forward (model → data); Statistics infers parameters backward (data → model)."
    },
    "how": {
      "vi": "Định lý Giới hạn Trung tâm (CLT) giải thích sự phổ quát của phân phối chuẩn: $$\\frac{\\bar{X}_n - \\mu}{\\sigma/\\sqrt{n}} \\xrightarrow{d} \\mathcal{N}(0,1)$$",
      "en": "The Central Limit Theorem explains normality of sample means: $$\\frac{\\bar{X}_n - \\mu}{\\sigma/\\sqrt{n}} \\xrightarrow{d} \\mathcal{N}(0,1)$$"
    },
    "why": {
      "vi": "Nền tảng trực tiếp của khoa học dữ liệu, thử nghiệm A/B, học máy và định lượng rủi ro.",
      "en": "Direct backbone of data science, A/B testing, machine learning, and risk modeling."
    },
    "specs": [
      [
        {
          "vi": "Tiên đề",
          "en": "Axioms"
        },
        "Kolmogorov ($P(\\Omega)=1, P(A)\\ge 0$)"
      ],
      [
        {
          "vi": "Phân phối chủ lực",
          "en": "Core dists"
        },
        "Bernoulli, Poisson, Normal, Student-$t$"
      ],
      [
        {
          "vi": "Suy diễn",
          "en": "Inference"
        },
        "MLE, Khoảng tin cậy, $p$-value"
      ]
    ],
    "fact": {
      "vi": "Mở ↗ Interactive Labs để thao tác trực tiếp trên Seeing Theory (Brown University).",
      "en": "Open ↗ Interactive Labs to explore Seeing Theory (Brown University) live."
    }
  },
  "rv-axioms": {
    "id": "rv-axioms",
    "level": 2,
    "parent": "overview",
    "scene": "rv-axioms",
    "children": [],
    "rel": [
      "distributions-clt",
      "inference-tests"
    ],
    "chapters": [
      "01"
    ],
    "title": {
      "vi": "Xác suất & Biến ngẫu nhiên",
      "en": "Probability & Random Variables"
    },
    "lead": {
      "vi": "Mọi mô hình ngẫu nhiên bắt đầu từ bộ ba không gian xác suất $(\\Omega, \\mathcal{F}, P)$.",
      "en": "Every stochastic model begins with a probability triple $(\\Omega, \\mathcal{F}, P)$."
    },
    "what": {
      "vi": "Biến ngẫu nhiên $X$ lượng hóa kết quả thí nghiệm; kỳ vọng đo tâm phân phối, phương sai đo độ phân tán.",
      "en": "Random variables quantify outcomes; expectation measures center and variance measures spread."
    },
    "how": {
      "vi": "Xác suất có điều kiện và công thức Bayes: $$P(A \\mid B) = \\frac{P(B \\mid A) P(A)}{P(B)}$$",
      "en": "Conditional probability and Bayes' rule: $$P(A \\mid B) = \\frac{P(B \\mid A) P(A)}{P(B)}$$"
    },
    "why": {
      "vi": "Cho phép cập nhật niềm tin nhất quán khi xuất hiện bằng chứng mới.",
      "en": "Allows coherent belief updating whenever new evidence arrives."
    },
    "specs": [
      [
        {
          "vi": "Tính tuyến tính",
          "en": "Linearity"
        },
        "$E[aX+bY] = aE[X]+bE[Y]$"
      ],
      [
        {
          "vi": "Bất đẳng thức",
          "en": "Inequalities"
        },
        "Markov, Chebyshev, Jensen"
      ]
    ],
    "fact": {
      "vi": "Kỳ vọng luôn có tính tuyến tính ngay cả khi $X$ và $Y$ KHÔNG độc lập.",
      "en": "Expectation is always linear even when $X$ and $Y$ are NOT independent."
    }
  },
  "distributions-clt": {
    "id": "distributions-clt",
    "level": 2,
    "parent": "overview",
    "scene": "distributions-clt",
    "children": [],
    "rel": [
      "rv-axioms",
      "inference-tests"
    ],
    "chapters": [
      "02"
    ],
    "title": {
      "vi": "Phân phối & Định lý giới hạn",
      "en": "Distributions & Limit Theorems"
    },
    "lead": {
      "vi": "Phân phối chuẩn xuất hiện khắp tự nhiên và thống kê nhờ định lý giới hạn trung tâm (CLT).",
      "en": "The Gaussian distribution appears everywhere thanks to the Central Limit Theorem (CLT)."
    },
    "what": {
      "vi": "Mô tả mật độ PDF / hàm khối PMF, hàm tích lũy CDF, các mô-men bậc cao và độ phân kỳ KL giữa hai phân phối.",
      "en": "Covers PDF/PMF, CDF, higher moments, and KL divergence between distributions."
    },
    "how": {
      "vi": "Hàm mật độ phân phối chuẩn: $$f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} \\exp\\!\\left(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\right)$$",
      "en": "Gaussian PDF: $$f(x) = \\frac{1}{\\sigma\\sqrt{2\\pi}} \\exp\\!\\left(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\right)$$"
    },
    "why": {
      "vi": "Cho phép chuẩn hóa điểm dữ liệu và xấp xỉ chính xác phân phối mẫu lớn.",
      "en": "Enables z-scoring and accurate large-sample approximations."
    },
    "specs": [
      [
        {
          "vi": "Rời rạc",
          "en": "Discrete"
        },
        "Bernoulli, Binomial, Poisson, Geometric"
      ],
      [
        {
          "vi": "Liên tục",
          "en": "Continuous"
        },
        "Uniform, Exponential, Normal, Gamma, Beta"
      ]
    ],
    "fact": {
      "vi": "Phân phối Maxwell–Boltzmann trong vật lý thống kê chính là chuẩn của 3 thành phần vận tốc Gauss độc lập.",
      "en": "The Maxwell–Boltzmann speed distribution arises from 3 independent Gaussian velocity components."
    }
  },
  "inference-tests": {
    "id": "inference-tests",
    "level": 2,
    "parent": "overview",
    "scene": "inference-tests",
    "children": [],
    "rel": [
      "rv-axioms",
      "distributions-clt"
    ],
    "chapters": [
      "03"
    ],
    "title": {
      "vi": "Kiểm định, MLE & Hồi quy",
      "en": "Testing, MLE & Regression"
    },
    "lead": {
      "vi": "Biến dữ liệu mẫu nhiễu thành quyết định có định lượng rủi ro sai lầm.",
      "en": "Turns noisy sample data into decisions with quantified error rates."
    },
    "what": {
      "vi": "Ước lượng hợp lý cực đại (MLE) tìm tham số phù hợp nhất với dữ liệu; kiểm định giả thuyết so sánh $H_0$ với $H_1$.",
      "en": "MLE finds parameters maximizing data likelihood; hypothesis testing weighs $H_0$ against $H_1$."
    },
    "how": {
      "vi": "Thống kê kiểm định chuẩn hóa: $$t = \\frac{\\bar{X} - \\mu_0}{s / \\sqrt{n}},\\quad \\text{Power} = 1 - \\beta$$",
      "en": "Student-$t$ statistic: $$t = \\frac{\\bar{X} - \\mu_0}{s / \\sqrt{n}},\\quad \\text{Power} = 1 - \\beta$$"
    },
    "why": {
      "vi": "Cơ sở bắt buộc của A/B testing, nghiên cứu lâm sàng và kiểm chứng mô hình AI.",
      "en": "Required foundation for A/B testing, clinical trials, and ML evaluation."
    },
    "specs": [
      [
        {
          "vi": "Sai lầm loại I",
          "en": "Type I error"
        },
        "$\\alpha = P(\\text{reject } H_0 \\mid H_0)$"
      ],
      [
        {
          "vi": "Lực kiểm định",
          "en": "Power"
        },
        "$1 - \\beta$ (tăng khi $n$ tăng)"
      ]
    ],
    "fact": {
      "vi": "$p$-value KHÔNG phải là xác suất $H_0$ đúng — nó là xác suất gặp dữ liệu cực đoan như vậy nếu $H_0$ đúng.",
      "en": "A $p$-value is NOT $P(H_0\\mid \\text{data})$ — it is $P(\\text{data as extreme} \\mid H_0)$."
    }
  }
};
