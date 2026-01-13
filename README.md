# Customer Journey MLE: Behavior Sequencing & Conversion Prediction

This project analyzes e-commerce user behavior as "sequences" (similar to genomic sequencing) to identify high-intent patterns and build a production-ready model to predict purchase propensity.

## 🚀 Project Overview
Using the **Retail Rocket** dataset, this repository demonstrates:
1.  **Behavioral Sequencing:** Visualizing the "DNA" of a user session (View -> Add to Cart -> Transaction).
2.  **Sequence Analysis:** Identifying transition probabilities and churn points using Markov-chain logic.
3.  **MLE Pipeline:** A modular Python system to preprocess raw clickstream data, engineer sequence-based features, and serve predictions via API.

## 📂 Repository Structure
- `notebooks/`: 
    - `01_sequence_eda.ipynb`: Interactive flow visualizations (Sankey Diagrams) and transition matrices.
    - `02_feature_engineering.ipynb`: Converting categorical sequences into ML-ready vectors.
- `src/`: Production-grade scripts for data processing and model serving.
- `data/`: (Local only) Retail Rocket dataset including events and item properties.

## 🛠️ Tech Stack
- **Environment Management:** `uv` (Fastest Python package manager)
- **Data Science:** `Pandas`, `NumPy`, `Scikit-Learn`, `XGBoost`
- **Visualizations:** `Plotly` (Interactive), `Seaborn`, `Matplotlib`
- **Engineering:** `FastAPI` (Planned), `Docker` (Planned)

## 🚦 Getting Started
1. **Install Dependencies:**
   ```bash
   uv sync