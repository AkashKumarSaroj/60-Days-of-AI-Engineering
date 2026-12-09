import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(float)


def train_two_layer_mlp() -> None:
    """From-scratch forward pass, MSE loss, and chain-rule backpropagation (Day 18)."""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (120, 3))
    y = (2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.8 * X[:, 2]).reshape(-1, 1)

    W1 = rng.normal(0, 0.3, (3, 8))
    b1 = np.zeros((1, 8))
    W2 = rng.normal(0, 0.3, (8, 1))
    b2 = np.zeros((1, 1))
    lr = 0.05

    for epoch in range(1, 201):
        # Forward propagation
        z1 = X @ W1 + b1
        a1 = relu(z1)
        y_hat = a1 @ W2 + b2

        loss = float(np.mean((y_hat - y) ** 2))

        # Backpropagation via Chain Rule
        d_yhat = 2.0 * (y_hat - y) / len(X)
        dW2 = a1.T @ d_yhat
        db2 = np.sum(d_yhat, axis=0, keepdims=True)

        da1 = d_yhat @ W2.T
        dz1 = da1 * relu_derivative(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient Descent update
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if epoch in (1, 100, 200):
            print(f"Epoch {epoch:03d} | MSE Loss: {loss:.4f}")


def autoregressive_generate(seed_tokens: list[str], steps: int = 5, temperature: float = 0.8) -> list[str]:
    """Simulates autoregressive next-token sampling P(w_t | w_<t) (Day 17)."""
    rng = np.random.default_rng(7)
    transitions = {
        "transformers": {"replace": 2.4, "scale": 1.8, "attend": 1.5},
        "replace": {"sequential": 2.6, "recurrent": 2.1, "slow": 1.2},
        "sequential": {"bottlenecks": 2.8, "loops": 1.9, "models": 1.3},
        "bottlenecks": {"with": 2.5, "using": 2.0, "via": 1.7},
        "with": {"parallel": 2.7, "self-attention": 2.5, "vectors": 1.1},
    }
    sequence = list(seed_tokens)
    for _ in range(steps):
        last = sequence[-1]
        candidates = transitions.get(last, {"parallel": 2.0, "self-attention": 1.8})
        words = list(candidates.keys())
        logits = np.array(list(candidates.values())) / max(temperature, 1e-3)
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)
        next_word = str(rng.choice(words, p=probs))
        sequence.append(next_word)
    return sequence


if __name__ == "__main__":
    print("=== Day 17: Autoregressive Token Generation P(w_t | w_<t) ===")
    generated = autoregressive_generate(["transformers"], steps=5, temperature=0.7)
    print("Generated Sequence:", " ".join(generated))

    print("\n=== Day 18: 2-Layer ReLU MLP Backpropagation ===")
    train_two_layer_mlp()
