# Health Insurance Premium Pricing & Risk Assessment 🛡️

### Hybrid GLM and ML Modelling Framework

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)

## 📝 Project Overview
This repository hosts a novel actuarial-machine learning hybrid framework designed to bridge the **Accuracy-Interpretability Gap** in regulated health insurance markets. Traditional models (GLMs) offer transparency but lack precision, while pure ML models offer precision but lack auditability. 

Our approach, **Base-Margin Residual Boosting (BMRB)**, integrates a Tweedie-distributed GLM baseline with an XGBoost refinement layer.

### Key Performance Indicators:
- **Accuracy Boost:** 40.83% improvement in MAE over traditional GLM.
- **Predictive Power:** 0.8822 R-Squared.
- **Fairness:** 0.9724 Gender Equality Metric (Passed Ethical Audit).

## 🚀 Features
- **Actuarial Grounding:** Uses Compound Poisson-Gamma (Tweedie) distributions to handle zero-inflated, skewed medical data.
- **Hybrid Architecture:** Implements log-space base-margin offsetting to ensure ML learns only non-linear residuals.
- **Explainable AI (XAI):** Native SHAP implementation providing transparent "Risk Receipts" for every prediction.
- **Ethical Safeguards:** Built-in fairness engine to detect and prevent demographic bias.
- **Interactive Dashboard:** Streamlit-based UI for real-time "What-If" analysis.

## 🛠️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Palitz/Health-Insurance-Hybrid-Pricing.git
  