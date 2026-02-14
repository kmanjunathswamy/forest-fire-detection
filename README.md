# 🔥 Forest Fire Detection & Resource Optimization

An end-to-end intelligent system that detects forest fires from aerial imagery and calculates the most efficient distribution of firefighting resources using **Computer Vision** and **Mathematical Optimization**.

---

## 🌟 Project Overview

In emergency response systems, rapid detection is critical — but **optimal logistics** is equally important.

This project addresses two major challenges:

1. **Automated Fire Detection**
   Uses **Ultralytics YOLOv11** to detect fire regions and estimate intensity from bounding box size and confidence score.

2. **Optimal Resource Allocation**
   Uses **PuLP** to solve a classical **Transportation Optimization Problem**, ensuring firefighting units are dispatched efficiently.

---

## 🛠️ Tech Stack

* **Deep Learning:** YOLOv11
* **Optimization:** PuLP (Linear Programming)
* **Web Framework:** Streamlit
* **Computer Vision:** OpenCV
* **Solver Engine:** COIN-OR CBC Solver

---

## 📂 Project Structure

```
FOREST_FIRE_PROJECT/
├── data/
│   └── test/
├── models/
│   ├── best.pt
│   └── best2.pt
├── outputs/
├── app.py
├── app1.py
├── fire_optimizer.py
└── requirements.txt
```

---

## 🚀 Features

### 1️⃣ Dual-Model Evaluation (`app.py`)

* Compare two YOLO models side-by-side
* Analyze detection sensitivity
* Compare resource requirements
* Evaluate logistical impact

---

### 2️⃣ Optimal Resource Routing

The optimization engine:

✔ Minimizes travel cost
✔ Respects station capacity
✔ Fulfills fire intensity demand

---

### 3️⃣ Visual Mapping

Generated Output Includes:

* **S0–S3:** Fire Stations
* **F0–Fn:** Fire Zones
* **Green Lines:** Optimal Routes
* **Red/Gray Lines:** Alternate Routes

---

# 🧮 Mathematical Model

The optimization problem is formulated as a **Linear Programming Transportation Model**.

---

## 🔹 Decision Variable

Let:

[
x_{ij}
]

= number of resource units sent
from station *i*
to fire zone *j*

---

## 🔹 Objective Function

Minimize total cost:

[
\textbf{Minimize } Z = \sum_{i=1}^{m} \sum_{j=1}^{n} c_{ij} x_{ij}
]

Where:

* ( c_{ij} ) = cost of sending one unit
  (distance × fire intensity factor)

---

## 🔹 Constraints

### 1️⃣ Supply Constraint (Station Capacity)

[
\sum_{j=1}^{n} x_{ij} \leq S_i \quad \forall i
]

Each station cannot exceed its available resources.

---

### 2️⃣ Demand Constraint (Fire Intensity Requirement)

[
\sum_{i=1}^{m} x_{ij} \geq D_j \quad \forall j
]

Each fire zone must receive enough resources to control the fire.

---

### 3️⃣ Non-Negativity Constraint

[
x_{ij} \geq 0
]

---

This is solved using **Linear Programming (LP)** via PuLP with the CBC solver.

---

## 💻 Setup & Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/yourusername/forest-fire-project.git
cd forest-fire-project
```

---

### 2️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

---

### 3️⃣ Run Application

```bash
streamlit run app.py
```

---

## 📊 Sample Results

| Metric           | Model 1    | Model 2    |
| ---------------- | ---------- | ---------- |
| Accuracy         | 94.2%      | 89.5%      |
| Total Allocation | 5200 Units | 4850 Units |
| Inference Time   | 0.22s      | 0.21s      |

---

## 👨‍💻 Developed By

**K. Manjunath Swamy**

