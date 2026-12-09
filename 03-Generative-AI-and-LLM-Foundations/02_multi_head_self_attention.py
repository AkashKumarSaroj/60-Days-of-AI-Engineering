import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V (Day 19)."""
    d_k = Q.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)

    if causal_mask:
        seq_len = Q.shape[0]
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)

    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def multi_head_attention(
    X: np.ndarray,
    num_heads: int = 2,
    seed: int = 42,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Splits embeddings into h parallel subspaces and concatenates head outputs."""
    rng = np.random.default_rng(seed)
    seq_len, d_model = X.shape
    assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    d_k = d_model // num_heads

    head_outputs = []
    head_weights = []

    for _ in range(num_heads):
        W_q = rng.normal(0, 0.5, (d_model, d_k))
        W_k = rng.normal(0, 0.5, (d_model, d_k))
        W_v = rng.normal(0, 0.5, (d_model, d_k))

        Q, K, V = X @ W_q, X @ W_k, X @ W_v
        out, weights = scaled_dot_product_attention(Q, K, V, causal_mask=True)
        head_outputs.append(out)
        head_weights.append(weights)

    concat = np.concatenate(head_outputs, axis=-1)
    W_o = rng.normal(0, 0.5, (d_model, d_model))
    return concat @ W_o, head_weights


if __name__ == "__main__":
    tokens = ["LLMs", "attend", "across", "context"]
    rng = np.random.default_rng(10)
    X = rng.normal(0, 1, (len(tokens), 6))

    output, all_weights = multi_head_attention(X, num_heads=2)
    print("Input Tokens:", tokens)
    print("Multi-Head Output Shape:", output.shape)
    print("\nHead 1 Causal Attention Weights:")
    print(np.round(all_weights[0], 3))
