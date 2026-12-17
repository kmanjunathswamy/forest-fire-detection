# 🔥 Forest Fire Detection & Resource Optimization System

> **Where Computer Vision Meets Operations Research — Saving Forests, One Smart Allocation at a Time.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-FF6B35?style=for-the-badge)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![PuLP](https://img.shields.io/badge/PuLP-Linear%20Programming-4CAF50?style=for-the-badge)](https://coin-or.github.io/pulp/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

---

## 🌍 The Big Picture

Every year, wildfires destroy millions of hectares of forest — and **response time is everything**. But detecting a fire is only half the battle. The real challenge? **Getting the right resources to the right place, at the right time.**

This project tackles both halves of that mission in one intelligent, end-to-end pipeline:

| 🔍 **Detect** | 🧠 **Optimize** |
|:---|:---|
| YOLOv11 spots fire zones in aerial drone/satellite imagery | Linear Programming routes fire engines from stations to zones |
| Intensity estimated from bounding box size + confidence | Travel cost minimized while respecting capacity & demand |

> **In short:** *See the fire. Understand the fire. Fight the fire — optimally.*

---

## ✨ Why This Project Stands Out

- 🎯 **Dual-Model Architecture** — Two YOLOv11 models trained on different dataset splits, compared side-by-side in a single dashboard
- 🧮 **Real Operations Research** — A genuine Transportation Problem solved via Linear Programming (not a toy example)
- 🖥️ **Interactive Dashboard** — Streamlit UI lets you compare models, visualize routes, and inspect detections in real time
- 📊 **Data-Driven Insights** — Quantified impact of train/val/test split strategy on real-world emergency logistics

---

## 🛠️ Tech Stack

| Layer | Technology | Role |
|:---|:---|:---|
| **Detection** | YOLOv11 (Ultralytics) | Real-time fire zone detection |
| **Optimization** | PuLP + CBC Solver | Linear Programming for resource allocation |
| **Interface** | Streamlit | Dual-dashboard comparison UI |
| **Vision** | OpenCV | Image preprocessing & annotation |
| **Language** | Python 3.10+ | Glue everything together |

---

## 🧪 The Experiment: Two Splits, One Question

> *Does how you split your data change how you fight fires?*

We trained **two identical YOLOv11 models** on the same dataset — but with different train/validation/test ratios — to measure the real-world impact of split strategy.

### 🔹 Model 1 — `70 / 15 / 15` Split
```
├── 70% → Training    ← Maximum learning exposure
├── 15% → Validation
└── 15% → Test
```
**Hypothesis:** More training data → higher detection accuracy.

### 🔹 Model 2 — `60 / 20 / 20` Split
```
├── 60% → Training    ← Slightly less exposure
├── 20% → Validation
└── 20% → Test        ← Stronger evaluation reliability
```
**Hypothesis:** Larger test set → more trustworthy generalization analysis.

### 🎯 What We're Measuring
- Model generalization & overfitting behavior
- Detection sensitivity on fire zones
- Downstream impact on **total resources allocated**

---

## 🚀 Features

### ✅ Dual-Model Comparison Dashboard
Compare detections from both trained weights side-by-side. See exactly where the models disagree — and what that means for resource allocation.

### ✅ Optimal Resource Routing
- **Objective:** Minimize `cost = Distance × Fire Intensity`
- **Constraints:** Station supply limits + fire zone demand requirements
- **Output:** Optimal station → fire zone assignment matrix

### ✅ Rich Visual Output
- 🗺️ Fire Stations (`S0`–`S3`) and Fire Zones (`F0`–`Fn`) mapped
- 🛣️ Optimized route visualization
- 🖼️ Annotated detection images with bounding boxes & confidence scores

---

## 🧮 The Math Behind the Magic

The optimizer solves a classic **Transportation Problem** via Linear Programming.

### 📌 Decision Variable
```
xᵢⱼ = resource units sent from station i → fire zone j
```

### 🎯 Objective Function
```
Minimize  Z = Σᵢ Σⱼ (cᵢⱼ × xᵢⱼ)
```
where `cᵢⱼ = distance × fire intensity factor`

### 🔒 Constraints

| # | Constraint | Formula | Meaning |
|:-:|:---|:---|:---|
| 1 | **Supply** | `Σⱼ xᵢⱼ ≤ Sᵢ` | Station can't send more than it has |
| 2 | **Demand** | `Σᵢ xᵢⱼ ≥ Dⱼ` | Every fire zone gets enough resources |
| 3 | **Non-negativity** | `xᵢⱼ ≥ 0` | No negative allocations |

---

## 📂 Project Structure

```
FOREST_FIRE_PROJECT/
├── data/                    # Dataset & annotations
├── models/
│   ├── best.pt              # 🥇 Model 1 — 70-15-15 split
│   └── best2.pt             # 🥈 Model 2 — 60-20-20 split
├── outputs/                 # Detection & route visualizations
├── app.py                   # 🎛️ Main dual-dashboard (Streamlit)
├── app1.py                  # Single-model app
├── fire_optimizer.py        # 🧮 LP solver module
└── requirements.txt
```

---

## 💻 Quick Start

```bash
# 1️⃣ Clone the repository
git clone https://github.com/kmanjunathswamy/forest-fire-detection.git
cd forest-fire-detection

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ Launch the dashboard
streamlit run app.py
```

> 🎉 Your browser will open automatically at `http://localhost:8501`

---

## 📈 Results: Head-to-Head Comparison

| Metric | 🥇 Model 1 (70-15-15) | 🥈 Model 2 (60-20-20) |
|:---|:---:|:---:|
| **Accuracy** | **94.2%** | 91.3% |
| **Total Resource Allocation** | 5200 units | 4980 units |
| **Inference Time** | 0.22s | 0.21s |

### 🔍 What the Numbers Say

- **Model 1** wins on raw accuracy — more training data clearly pays off.
- **Model 2** offers a stronger, more trustworthy evaluation — larger test set = less variance in performance estimates.
- **The takeaway:** Dataset split strategy isn't just an academic detail — it **directly shapes real-world emergency response logistics.**

---

## 🎯 Conclusion

> *Detection accuracy and allocation strategy are two sides of the same life-saving coin.*

- ✅ Model 1 achieved **higher accuracy** — larger training exposure wins.
- ✅ Model 2 delivered **stronger evaluation validity** — larger test split reduces blind spots.
- ✅ Dataset split strategy **significantly impacts emergency response logistics** — choose deliberately.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!  
Feel free to ⭐ star the repo, 🍴 fork it, and submit a PR.

---

## 👨‍💻 Author

**K. Manjunatha Swamy**

[![GitHub](https://img.shields.io/badge/GitHub-kmanjunathswamy-181717?style=for-the-badge&logo=github)](https://github.com/kmanjunathswamy)

---

<div align="center">

### 🔥 *"Detect faster. Allocate smarter. Save more forests."*

**If this project helped you, drop a ⭐ — it means a lot!**

</div>
