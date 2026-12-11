import numpy as np


class LoRALinearLayer:
    """Implements W_updated = W_0 + (alpha / r) * (B @ A) with frozen base weights (Day 43)."""

    def __init__(self, d_in: int, d_out: int, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W0 = rng.normal(0, 0.02, (d_in, d_out))  # Frozen pretrained weight matrix
        self.A = rng.normal(0, 0.02, (d_in, rank))    # Trainable down-projection
        self.B = np.zeros((rank, d_out))              # Zero-initialized up-projection
        self.scaling = alpha / rank

    def forward(self, x: np.ndarray) -> np.ndarray:
        base_out = x @ self.W0
        lora_out = (x @ self.A @ self.B) * self.scaling
        return base_out + lora_out

    def parameter_stats(self) -> dict[str, float]:
        frozen = self.W0.size
        trainable = self.A.size + self.B.size
        pct = (trainable / frozen) * 100.0
        return {"frozen_params": frozen, "trainable_lora_params": trainable, "trainable_pct": round(pct, 3)}


def estimate_vram_gb(num_params_billions: float, rank_fraction: float = 0.01) -> dict[str, float]:
    """Compares base + adapter memory footprint for 16-bit LoRA vs. 4-bit QLoRA (Day 45)."""
    fp16_base_gb = num_params_billions * 2.0
    nf4_base_gb = num_params_billions * 0.55  # 4-bit NF4 + double quantization overhead
    adapter_and_opt_gb = (num_params_billions * rank_fraction) * 12.0  # FP16 weights + grads + Adam states

    return {
        "fp16_lora_total_gb": round(fp16_base_gb + adapter_and_opt_gb, 2),
        "qlora_4bit_total_gb": round(nf4_base_gb + adapter_and_opt_gb, 2),
    }


if __name__ == "__main__":
    layer = LoRALinearLayer(d_in=1024, d_out=1024, rank=8, alpha=16.0)
    sample_x = np.ones((2, 1024))
    out = layer.forward(sample_x)
    print("LoRA Output Shape:", out.shape)
    print("Parameter Audit:", layer.parameter_stats())
    print("7B Model Memory Benchmark (GB):", estimate_vram_gb(num_params_billions=7.0))
