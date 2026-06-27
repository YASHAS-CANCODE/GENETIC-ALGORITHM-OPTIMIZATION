# Genetic Algorithms for Optimization in Machine Learning

### 👤 Submission Portfolio
* **Intern ID:** `CITS3508`
* **Domain:** Machine Learning & Evolutionary Computation
* **Project Scope:** Feature Selection & Automated Hyperparameter Optimization

---

## 📌 Project Overview

This repository contains a modular **Genetic Algorithm (GA) Optimization Suite** designed for Machine Learning pipelines. It demonstrates how evolutionary algorithms can find optimal configurations in large, complex, non-differentiable search spaces. 

The project applies Genetic Algorithms to two critical machine learning challenges:
1. **Automated Feature Selection**: Reducing dataset dimensionality to improve model performance and reduce overfitting.
2. **Hyperparameter Tuning**: Finding the optimal settings for a classifier (Support Vector Machine) and comparing results against standard Random Search.

To make the evolutionary process easy to understand and present, the project includes an interactive **Streamlit Dashboard** that visualizes the population evolution, selection pressures, and fitness landscape in real-time (including a 3D visualization of the search space).

---

## ⚙️ Core Concepts of Genetic Algorithms

Genetic Algorithms mimic natural selection by maintaining a population of candidate solutions (chromosomes) and evolving them over generations using three operators:

```
[Initial Population] ──> [Evaluate Fitness] ──> [Selection] ──> [Crossover] ──> [Mutation] ──> [Elitism & Next Gen]
         ▲                                                                                          │
         └───────────────────────────────── Repeat for N Generations ───────────────────────────────┘
```

1. **Chromosome Representation**:
   * **Feature Selection**: Represented as a binary string (e.g., `[1, 0, 1, 0, 1...]`) indicating whether features are active or inactive.
   * **Hyperparameter Tuning**: Represented as a structured dictionary of numerical parameters (continuous float $C$, continuous float $gamma$) and categorical parameters (kernel type).
2. **Fitness Function**:
   * Measures how "good" a candidate solution is. In this project, fitness is derived from the **cross-validated classification accuracy** of models trained using those features or parameters.
3. **Crossover & Mutation**:
   * **Crossover**: Swaps genetic material between parents (e.g., uniform crossover) to combine good traits.
   * **Mutation**: Introduces small, random modifications to genes (bit-flip for binary, Gaussian perturbation for continuous values) to explore new areas and avoid local minima.
4. **Elitism**:
   * Automatically copies the absolute best-performing individuals to the next generation without modification, preventing loss of the historical best solution.

---

## 📁 Repository Structure

```
genetic-algorithm-optimization/
│
├── core/
│   ├── __init__.py
│   └── ga_engine.py          # Generic & reusable GA evolution engine
│
├── tasks/
│   ├── __init__.py
│   ├── feature_selection.py  # Binary GA feature selection wrapper
│   └── hyperparam_tuning.py  # Mixed-gene hyperparameter optimization pipeline
│
├── app.py                    # Interactive Streamlit dashboard and visualizer
├── requirements.txt          # Project dependencies
└── README.md                 # Project documentation (this file)
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Clone and Setup Environment
Navigate to the project root directory and create a virtual environment:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Run the Streamlit Dashboard
Launch the interactive web application to see the optimization running live:

```bash
streamlit run app.py
```

### 4. Run Scripts via Command Line (Optional)
You can also run the optimization tasks directly from your terminal to print results:

```bash
# Run Feature Selection GA
python tasks/feature_selection.py

# Run Hyperparameter Tuning GA
python tasks/hyperparam_tuning.py
```

---

## 📊 Sample Optimization Results

### A. Feature Selection (Breast Cancer Dataset)
* **Goal**: Maximize classifier cross-validated accuracy while minimizing the number of features.
* **Fitness Metric**: $0.9 \times \text{Accuracy} + 0.1 \times (1 - \text{Feature Ratio})$

| Metric | Baseline (All Features) | GA Optimized | Improvement / Reduction |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 95.08% | **96.84%** | **+1.76% (Higher Accuracy)** |
| **Feature Count** | 30 Features | **11 Features** | **63.3% Fewer Features** |

### B. Hyperparameter Optimization (SVM Tuning)
* **Goal**: Optimize SVM parameters ($C$, $gamma$, and $kernel$).
* **Comparison**: Genetic Algorithm vs. Random Search (equal budget of 180 model evaluations).

| Optimizer | Best Parameters Found | CV Accuracy achieved | Time Taken |
| :--- | :--- | :--- | :--- |
| **Genetic Algorithm (GA)** | $C=1.235$, $gamma=0.041$, kernel=`'linear'` | **97.89%** | ~1.4 seconds |
| **Random Search** | $C=52.812$, $gamma=0.002$, kernel=`'linear'` | 96.67% | ~1.3 seconds |

---

## 🛡️ License and Intern Credits
* This project is prepared as an academic/internship submission.
* **Internship Reference ID:** `CITS3508`
