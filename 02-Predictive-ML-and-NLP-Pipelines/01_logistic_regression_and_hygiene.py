import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def audit_sample_adequacy(df: pd.DataFrame, min_rows_per_feature: int = 50) -> None:
    """Checks the 50:1 sample-to-feature adequacy rule before training."""
    n_samples, n_features = df.shape
    required = n_features * min_rows_per_feature
    status = "PASS" if n_samples >= required else "WARNING (High Overfit Risk)"
    print(f"Samples: {n_samples} | Features: {n_features} | Required: {required} -> {status}")


def prune_multicollinear_features(df: pd.DataFrame, threshold: float = 0.85) -> pd.DataFrame:
    """Drops redundant numeric features with absolute Pearson correlation above threshold."""
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if to_drop:
        print(f"Dropping multicollinear features: {to_drop}")
    return df.drop(columns=to_drop)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 400
    study_hours = rng.normal(5.0, 1.5, n)
    # Deliberately collinear feature to test pruning
    study_minutes = study_hours * 60 + rng.normal(0, 1.0, n)
    attendance_pct = rng.uniform(55, 100, n)
    track = rng.choice(["AI", "Data", "Cloud"], size=n)

    logit = -4.5 + 0.65 * study_hours + 0.03 * attendance_pct + (track == "AI") * 0.5
    prob = 1 / (1 + np.exp(-logit))
    passed = (rng.uniform(0, 1, n) < prob).astype(int)

    raw_df = pd.DataFrame(
        {
            "study_hours": study_hours,
            "study_minutes": study_minutes,
            "attendance_pct": attendance_pct,
            "track": track,
        }
    )

    # k-1 dummy encoding (drop_first=True avoids the dummy variable trap)
    encoded_df = pd.get_dummies(raw_df, columns=["track"], drop_first=True, dtype=float)
    clean_df = prune_multicollinear_features(encoded_df, threshold=0.85)
    audit_sample_adequacy(clean_df, min_rows_per_feature=50)

    X_train, X_test, y_train, y_test = train_test_split(
        clean_df, passed, test_size=0.25, random_state=42, stratify=passed
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(random_state=42)
    clf.fit(X_train_scaled, y_train)
    preds = clf.predict(X_test_scaled)

    print("\nConfusion Matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification Report:\n", classification_report(y_test, preds, digits=3))
