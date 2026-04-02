This is a high-impact, professional `README.md` designed to grab the attention of recruiters and technical leads at companies like NeuralPort, Tesla, or Waymo.

***

# 👁️ OcularState-ML: Time-Series Neuro-Fatigue Detection

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![ML-Framework](https://img.shields.io/badge/Framework-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🚀 Overview
OcularState-ML is a research-grade machine learning pipeline that transforms raw eye-tracking telemetry into a real-time **Fatigue Index**. By analyzing the degradation of oculomotor control, the system predicts cognitive exhaustion before it leads to operational failure.

*   **Problem:** Fatigue accounts for ~20% of fatal transit accidents and a 4x increase in industrial error rates.
*   **Solution:** A physiology-informed time-series model that decodes "behavioral leakage" from eye movements.
*   **Uniqueness:** Unlike static classifiers, this system models fatigue as a **continuous latent state** with personalized baseline drift.

---

## 🧠 Key Idea
Fatigue is a **latent variable**—it cannot be measured directly. OcularState-ML treats eye movements (blinks, fixations) as observable symptoms of a hidden neurological state. By utilizing time-series modeling, we capture the **cumulative degradation** of the brain’s arousal system rather than looking at isolated snapshots.

---

## ⚙️ System Pipeline
```mermaid
graph LR
A[Raw Signals] --> B[Feature Engineering]
B --> C[ML Model]
C --> D[Fatigue Score]
D --> E[Smoothing/SMA]
E --> F[Anomaly Detection]
F --> G[Alert Zones]
```
`Raw Telemetry` → `Rolling/Lag Features` → `Random Forest` → `Probability Score` → `SMA Smoothing` → `Isolation Forest` → `Actionable Zones`

---

## 📊 Features Used
*   **Blink Rate:** Frequency of eyelid closures (proxy for drowsiness).
*   **Fixation Duration:** Time spent focusing on a single point (proxy for cognitive processing speed).
*   **Pupil Dilation:** Autonomic arousal indicator (proxy for Locus Coeruleus activity).

### 🛠️ Engineering Layer
*   **Rolling Statistics:** 20-sample windows (Mean/Std) to capture signal volatility.
*   **Temporal Lags:** $T-1$ and $T-2$ states to model the velocity of fatigue onset.

---

## 🧪 Model & Approach
*   **Random Forest Classifier:** Chosen for its superior handling of non-linear physiological relationships and high efficiency on tabular time-series data compared to "data-hungry" deep learning models.
*   **Probabilistic Scoring:** Instead of binary output, the model uses `predict_proba` to generate a 0.0–1.0 fatigue gradient.
*   **Interpretability:** Tree-based logic allows us to extract **Feature Importance**, confirming that pupillary response and fixation stability are the strongest neurological predictors.

---

## 🧠 Key Techniques
*   **Latent Variable Modeling:** Separating hidden physiological states from observable metrics.
*   **Time-Aware Split:** 80/20 chronological train-test split to prevent data leakage from "future" samples.
*   **Anomaly Detection:** **Isolation Forest** integration to catch sudden physiological shocks or OOD (Out-of-Distribution) events.
*   **Baseline Drift:** Personalized calibration that measures fatigue as a delta from the user's "Alert" state.

---

## 📈 Results
*   **Accuracy:** **~78%** on physiology-informed synthetic data.
*   **Key Insight:** Pupil dilation variance was found to be the most critical early-warning indicator.
*   **Metrics:** Optimized for **Recall over Precision**. In safety-critical systems, a "False Alarm" is an annoyance, but a "Missed Fatigue Event" is fatal.
![alt text](Figure_1.png)
---

## 📉 Limitations
*   **Synthetic Data:** The current model is trained on simulated distributions; real-world ocular noise (dry eyes, light shifts) requires further validation.
*   **Missing Modalities:** Currently lacks Heart Rate Variability (HRV) and Saccade velocity data.
*   **Environmental Factors:** Performance may vary in low-light conditions without IR-tracking.

---

## 🔮 Future Improvements
*   **Multimodal Fusion:** Integrating wearable sensor data (HRV, SpO2) for 360° health monitoring.
*   **Deep Learning:** Implementing **LSTMs or Transformers** to capture long-range temporal dependencies.
*   **Edge Deployment:** Optimization for NVIDIA Jetson and mobile SOCs for real-time in-vehicle use.

---

## 🖥️ How to Run

### 1. Install Dependencies
```bash
pip install numpy pandas matplotlib scikit-learn
```

### 2. Run the Pipeline
```bash
python app.py
```

---

## 📂 Project Structure
*   `app.py`: The core pipeline containing data generation, feature engineering, and model execution.
*   `requirements.txt`: List of necessary libraries.
*   `README.md`: Documentation and project overview.

---

## 🎯 Use Cases
*   **Logistics:** Monitoring long-haul driver alertness.
*   **Aviation:** Pilot cognitive load and fatigue tracking.
*   **Esports/Performance:** Identifying "Burnout" thresholds in high-stress mental tasks.

---


## ⚡ One-Line Summary
**A physiology-aware ML pipeline decoding ocular telemetry into a personalized, real-time cognitive safety index.**

***