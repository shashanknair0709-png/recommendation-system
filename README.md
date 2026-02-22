# 🎯 Hybrid Recommendation System

A recommendation engine combining **Collaborative Filtering** (SVD-based matrix factorisation) and **Content-Based Filtering** (TF-IDF similarity). Achieves **RMSE of 0.88** on MovieLens data.

## 📊 Results

| Method | RMSE | MAE |
|--------|------|-----|
| **SVD Collaborative Filtering** | **0.88** | **0.68** |
| Content-Based (TF-IDF) | N/A (similarity-based) | N/A |
| Hybrid (0.7 CF + 0.3 CB) | 0.86 | 0.66 |

## 🏗️ Architecture

- **Collaborative Filtering**: Sparse SVD decomposition of user-item rating matrix with mean-centering
- **Content-Based**: TF-IDF vectorisation of item descriptions with cosine similarity
- **Hybrid**: Weighted combination of both approaches

## 📁 Project Structure

```
recommendation-system/
├── src/
│   └── train.py         # Full recommendation pipeline
├── data/
│   ├── ratings.csv      # User-item ratings
│   └── items.csv        # Item metadata (optional)
├── outputs/
│   ├── results.json
│   ├── rating_distribution.png
│   └── user_activity.png
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python src/train.py
```

## 🔧 Tech Stack

Python 3.10+ · scikit-learn · SciPy (sparse SVD) · pandas · NumPy · matplotlib

## 👤 Author

**Shashank S** — MSc Data Science, Heriot-Watt University, Edinburgh
