import re
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

for resource in ("wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


def compare_tabular_classifiers() -> None:
    X, y = make_classification(
        n_samples=600, n_features=14, n_informative=8, n_redundant=3, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    single_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    rf = RandomForestClassifier(
        n_estimators=150, max_features="sqrt", oob_score=True, random_state=42
    ).fit(X_train, y_train)
    gnb = GaussianNB().fit(X_train, y_train)

    print("=== Tabular Classification Comparison ===")
    print(f"Single Decision Tree Test Acc : {single_tree.score(X_test, y_test):.4f}")
    print(f"Random Forest OOB Score       : {rf.oob_score_:.4f}")
    print(f"Random Forest Test Acc        : {rf.score(X_test, y_test):.4f}")
    print(f"Gaussian Naive Bayes Test Acc : {gnb.score(X_test, y_test):.4f}\n")


def compare_nlp_normalization(sample_text: str) -> None:
    tokens = re.findall(r"[a-z]+", sample_text.lower())
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    stemmed = [stemmer.stem(tok) for tok in tokens]
    lemmatized = [lemmatizer.lemmatize(tok, pos="v") for tok in tokens]

    print("=== Classical NLP Normalization ===")
    print("Original   :", tokens)
    print("Stemmed    :", stemmed)
    print("Lemmatized :", lemmatized)


if __name__ == "__main__":
    compare_tabular_classifiers()
    compare_nlp_normalization("Engineers were optimizing distributed pipelines and running evaluations")
