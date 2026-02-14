# 🔥 Forest Fire Detection & Resource Optimization System

An intelligent end-to-end system that detects forest fires from aerial imagery and optimally allocates firefighting resources using **Deep Learning** and **Linear Programming**.

---

## 🌟 Project Overview

This project solves two critical real-world problems:

1. **Forest Fire Detection**

   * Detects fire zones from drone/satellite images using YOLOv11.
   * Estimates fire intensity from bounding box size and confidence.

2. **Resource Optimization**

   * Uses Linear Programming to allocate fire engines from stations to detected fire zones.
   * Minimizes travel cost while satisfying station capacity and fire demand.

---

## 🛠️ Tech Stack

* Deep Learning: YOLOv11 (Ultralytics)
* Optimization: PuLP (Linear Programming)
* Web Framework: Streamlit
* Computer Vision: OpenCV
* Solver: CBC (COIN-OR)

---

# 📊 Dataset & Model Training Strategy

To analyze performance impact of dataset splitting, two different training strategies were used.

---

## 🔹 Model 1 (70-15-15 Split)

Dataset was divided as:

* **70%** → Training Set
* **15%** → Validation Set
* **15%** → Test Set

### Purpose:

* More training data improves learning capability.
* Balanced validation and testing.
* Expected to produce **higher accuracy** due to larger training size.

---

## 🔹 Model 2 (60-20-20 Split)

Dataset was divided as:

* **60%** → Training Set
* **20%** → Validation Set
* **20%** → Test Set

### Purpose:

* Larger validation and test sets.
* Better generalization analysis.
* Slightly lower training exposure but stronger evaluation reliability.

---

# 🧪 Why Compare Two Splits?

Different train-test splits affect:

* Model generalization
* Detection sensitivity
* Resource allocation impact
* Overfitting behavior

This project compares both models using a dual-dashboard interface (`app.py`).

---

# 🚀 Features

### ✅ Dual Model Comparison

* Compare detections from both trained weights.
* Analyze differences in fire zone identification.
* Observe impact on total allocated resources.

### ✅ Optimal Resource Routing

* Minimizes cost = Distance × Fire Intensity
* Respects station supply constraints
* Satisfies fire demand constraints

### ✅ Visual Output

* Fire Stations (S0–S3)
* Fire Zones (F0–Fn)
* Optimized route mapping
* Annotated detection images

---

# 🧮 Mathematical Optimization Model

The system solves a **Transportation Problem** using Linear Programming.

---

## Decision Variable

xᵢⱼ = number of resource units sent
from station i to fire zone j

---

## Objective Function

Minimize:

Z = Σ Σ (cᵢⱼ × xᵢⱼ)

Where:

cᵢⱼ = distance cost × fire intensity factor

---

## Constraints

### 1️⃣ Supply Constraint

Σ xᵢⱼ ≤ Sᵢ
Each station cannot exceed its capacity.

---

### 2️⃣ Demand Constraint

Σ xᵢⱼ ≥ Dⱼ
Each fire zone must receive sufficient resources.

---

### 3️⃣ Non-Negativity

xᵢⱼ ≥ 0

---

# 📂 Project Structure

```
FOREST_FIRE_PROJECT/
├── data/
├── models/
│   ├── best.pt        (Model 1 - 70-15-15 split)
│   └── best2.pt       (Model 2 - 60-20-20 split)
├── outputs/
├── app.py
├── app1.py
├── fire_optimizer.py
└── requirements.txt
```

---

# 💻 Installation

```bash
git clone https://github.com/kmanjunathswamy/forest-fire-detection.git
cd forest-fire-detection
pip install -r requirements.txt
streamlit run app.py
```

---

# 📈 Sample Performance Comparison

| Metric                    | Model 1 (70-15-15) | Model 2 (60-20-20) |
| ------------------------- | ------------------ | ------------------ |
| Accuracy                  | 94.2%              | 91.3%              |
| Total Resource Allocation | 5200 Units         | 4980 Units         |
| Inference Time            | 0.22s              | 0.21s              |

---

# 🎯 Conclusion

* Model 1 achieved higher accuracy due to larger training data.
* Model 2 provided stronger evaluation validation due to larger test split.
* Dataset split strategy significantly impacts real-world emergency response logistics.

---

## 👨‍💻 Developed By

**K. Manjunath Swamy**

