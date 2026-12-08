# Module 02: Predictive ML, Unsupervised Manifolds & Classical NLP (Part 2)

**Roadmap Coverage:** Days 13 – 16 (`#60DaysOfAIEngineering`)  
**Course Reference:** Python for Data Science and Machine Learning Essential Training (Part 2)  
**Core Stack:** Python, NumPy, Pandas, Scikit-Learn, NLTK

---

## Engineering Milestones Covered (Days 13–16)

| Day | Topic | Key Engineering Takeaways |
| :--- | :--- | :--- |
| **Day 13** | **ML Taxonomy & Design Paradigms** | Parametric (OLS, Logistic Regression — low variance, higher bias) vs. Non-Parametric (k-NN, Decision Trees — flexible boundaries, pruning required), and strict fit/transform isolation. |
| **Day 14** | **Logistic Classification & Hygiene** | Sigmoid log-odds transformation, enforcing the 50:1 sample-to-feature adequacy rule, multicollinearity pruning, `k-1` dummy encoding (`drop_first=True`), and Confusion Matrix / Precision-Recall diagnostics. |
| **Day 15** | **Clustering & PCA Compression** | Centroid-based K-Means vs. density-based DBSCAN (isolating anomalies as `-1` noise labels), and Principal Component Analysis (PCA) preserving >95% variance on orthogonal axes. |
| **Day 16** | **Ensembles & NLP Normalization** | Random Forest bagging (`max_features='sqrt'`) with Out-of-Bag (OOB) validation, Gaussian Naïve Bayes, and text normalization comparing Porter Stemming vs. WordNet Lemmatization. |

---

## Scripts in This Module

1. `01_logistic_regression_and_hygiene.py` — Sample-adequacy audit, correlation pruning, `drop_first=True` encoding, and Logistic Regression evaluation via confusion matrix & classification report.
2. `02_clustering_and_pca_manifold.py` — K-Means vs. DBSCAN noise-outlier detection (`-1` label) and PCA dimensionality reduction retaining >95% explained variance.
3. `03_ensembles_and_nlp_normalization.py` — Single Decision Tree vs. Random Forest OOB generalization score, Gaussian Naïve Bayes classifier, and Stemming vs. Lemmatization NLP pipeline.
