"""
src/model.py
Causal Decoder-only Transformer LM strictly from scratch in PyTorch.
Architecture: Pre-norm RMSNorm, RoPE, SwiGLU MLP, Causal Self-Attention (explicit mask),
and tied input/output embeddings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    max_seq_len: int = 512
    n_layers: int = 4
    d_model: int = 192
    n_heads: int = 6
    d_ff: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    use_rope: bool = True
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if self.use_rope and head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even when use_rope=True")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict:
        return asdict(self)


# Scaling grid configurations (~5M, ~12M, ~25M, ~50M total parameters with vocab=16000)
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "5m": ModelConfig(
        vocab_size=16000,
        max_seq_len=512,
        n_layers=4,
        d_model=192,
        n_heads=6,
        d_ff=512,
    ),
    "12m": ModelConfig(
        vocab_size=16000,
        max_seq_len=512,
        n_layers=6,
        d_model=320,
        n_heads=5,
        d_ff=832,
    ),
    "25m": ModelConfig(
        vocab_size=16000,
        max_seq_len=512,
        n_layers=8,
        d_model=448,
        n_heads=7,
        d_ff=1152,
    ),
    "50m": ModelConfig(
        vocab_size=16000,
        max_seq_len=512,
        n_layers=10,
        d_model=576,
        n_heads=9,
        d_ff=1536,
    ),
    "200m": ModelConfig(
        vocab_size=16000,
        max_seq_len=512,
        n_layers=14,
        d_model=1024,
        n_heads=16,
        d_ff=2816,
    ),
}


def get_model_config(name: str, **overrides) -> ModelConfig:
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model config '{name}'. Available: {list(MODEL_CONFIGS)}")
    cfg_dict = MODEL_CONFIGS[name].to_dict()
    cfg_dict.update(overrides)
    return ModelConfig(**cfg_dict)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization implemented from scratch."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_fp32 * rms).to(orig_dtype)
        return out * self.weight


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables of shape (1, 1, max_seq_len, head_dim) in float32."""
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim)
    cos = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
    sin = emb.sin().unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dimension in half and rotate: (x1, x2) -> (-x2, x1)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Positional Embeddings to Q and K of shape (B, H, T, head_dim)."""
    seq_len = q.shape[2]
    cos_t = cos[:, :, :seq_len, :]
    sin_t = sin[:, :, :seq_len, :]
    q_dtype, k_dtype = q.dtype, k.dtype
    q_rot = (q.float() * cos_t + rotate_half(q.float()) * sin_t).to(q_dtype)
    k_rot = (k.float() * cos_t + rotate_half(k.float()) * sin_t).to(k_dtype)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention strictly from scratch using torch.matmul."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.use_rope = cfg.use_rope
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Explicit upper-triangular causal mask: True indicates masked (future) positions.
        mask = torch.triu(
            torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.max_seq_len, cfg.max_seq_len), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # Linear projections and reshape to (B, H, T, head_dim)
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            if cos is None or sin is None:
                raise ValueError("cos and sin RoPE caches must be provided when use_rope=True")
            q, k = apply_rope(q, k, cos, sin)

        # Scaled dot-product attention scores: (B, H, T, T)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply explicit causal mask in float32 for numerical stability in fp16/bf16
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores_fp32 = scores.float().masked_fill(mask, float("-inf"))
        attn_weights = F.softmax(scores_fp32, dim=-1).to(x.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum of values: (B, H, T, head_dim) -> (B, T, d_model)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_dropout(self.wo(out))
        return out


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))


class TransformerBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos=cos, sin=sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class CausalLM(nn.Module):
    """Decoder-only Causal Language Model built from PyTorch low-level primitives."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        if cfg.use_rope:
            cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * n_layers) for deep stability
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.cfg.max_seq_len})"
            )

        x = self.emb_dropout(self.tok_emb(input_ids))
        for block in self.blocks:
            x = block(x, cos=self.rope_cos, sin=self.rope_sin)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss

    def count_parameters(self) -> Dict[str, int]:
        """Count unique trainable parameters (properly handling tied weights)."""
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        emb = self.tok_emb.weight.numel()
        return {
            "total": total,
            "embedding": emb,
            "non_embedding": total - emb,
        }

    def estimate_flops_per_token(self) -> Dict[str, float]:
        """Return theoretical training FLOPs per token under the 6*N approximation."""
        counts = self.count_parameters()
        return {
            "flops_per_token_total": 6.0 * counts["total"],
            "flops_per_token_non_emb": 6.0 * counts["non_embedding"],
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive generation (greedy when temperature <= 0)."""
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < vals[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits.float(), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Mandatory A.3 Verification & Sanity Checks
# ---------------------------------------------------------------------------

def check_causal_mask_leakage(device: torch.device) -> None:
    """(a) Perturbing future tokens (> t) must produce exactly 0.0 diff in logits at positions <= t."""
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256, max_seq_len=64, n_layers=3, d_model=64, n_heads=4, d_ff=192, dropout=0.0
    )
    model = CausalLM(cfg).to(device).eval()

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    with torch.no_grad():
        logits_orig, _ = model(x)

    max_leak = 0.0
    for t in [0, 5, 15, 30]:
        x_mod = x.clone()
        x_mod[:, t + 1 :] = (x_mod[:, t + 1 :] + 7) % cfg.vocab_size
        with torch.no_grad():
            logits_mod, _ = model(x_mod)
        diff = (logits_orig[:, : t + 1, :] - logits_mod[:, : t + 1, :]).abs().max().item()
        max_leak = max(max_leak, diff)
        assert diff == 0.0, f"Causal leakage detected at t={t}: max_abs_diff={diff}"

    print(f"[PASS] (a) Causal mask leakage check: max_abs_diff = {max_leak:.1e} (exact 0.0)")


def check_overfit_tiny_batch(device: torch.device) -> None:
    """(b) Verify model can overfit a single tiny batch to loss < 0.05."""
    torch.manual_seed(123)
    cfg = get_model_config("5m", max_seq_len=64, dropout=0.0)
    model = CausalLM(cfg).to(device).train()

    # Fixed tiny batch (B=2, T=32)
    tokens = torch.randint(0, cfg.vocab_size, (2, 33), device=device)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    final_loss = float("inf")
    for step in range(1, 151):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.05:
            break

    assert final_loss < 0.05, f"Failed to overfit tiny batch: final_loss={final_loss:.4f}"
    print(f"[PASS] (b) Overfit tiny batch check: reached loss = {final_loss:.4f} (< 0.05) in {step} steps")


def check_attention_equivalence(device: torch.device) -> None:
    """(c) Custom CausalSelfAttention matches torch.nn.MultiheadAttention (< 1e-5 max abs diff)."""
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=256,
        max_seq_len=64,
        n_layers=1,
        d_model=128,
        n_heads=4,
        d_ff=256,
        dropout=0.0,
        use_rope=False,
    )
    custom_attn = CausalSelfAttention(cfg).to(device).eval()

    # Reference PyTorch MultiheadAttention (ONLY used here for verification)
    ref_mha = nn.MultiheadAttention(
        embed_dim=cfg.d_model,
        num_heads=cfg.n_heads,
        dropout=0.0,
        bias=False,
        batch_first=True,
    ).to(device).eval()

    with torch.no_grad():
        ref_mha.in_proj_weight.copy_(
            torch.cat(
                [custom_attn.wq.weight, custom_attn.wk.weight, custom_attn.wv.weight],
                dim=0,
            )
        )
        ref_mha.out_proj.weight.copy_(custom_attn.wo.weight)

        bsz, seq_len = 3, 24
        x = torch.randn(bsz, seq_len, cfg.d_model, device=device)
        out_custom = custom_attn(x)

        triu = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
        attn_mask = torch.zeros(seq_len, seq_len, dtype=x.dtype, device=device).masked_fill(
            triu, float("-inf")
        )
        out_ref, _ = ref_mha(x, x, x, attn_mask=attn_mask, need_weights=False)

        max_diff = (out_custom - out_ref).abs().max().item()

    assert max_diff < 1e-5, f"Attention mismatch vs nn.MultiheadAttention: max_abs_diff={max_diff}"
    print(f"[PASS] (c) Attention equivalence check: max_abs_diff = {max_diff:.2e} (< 1e-5)")


def print_scaling_grid_summary() -> None:
    print("\n=== Scaling Grid Parameter & Theoretical FLOPs Summary ===")
    header = f"{'Name':<6} {'L':>3} {'d':>4} {'H':>3} {'dff':>5} {'N_emb':>10} {'N_non_emb':>11} {'N_total':>11} {'6*N_tot/tok':>13}"
    print(header)
    print("-" * len(header))
    for name, cfg in MODEL_CONFIGS.items():
        m = CausalLM(cfg)
        c = m.count_parameters()
        f = m.estimate_flops_per_token()
        print(
            f"{name:<6} {cfg.n_layers:>3} {cfg.d_model:>4} {cfg.n_heads:>3} {cfg.d_ff:>5} "
            f"{c['embedding']:>10,} {c['non_embedding']:>11,} {c['total']:>11,} {f['flops_per_token_total']:>13.3e}"
        )


if __name__ == "__main__":
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running A.3 mandatory sanity checks on device: {run_device}")
    print_scaling_grid_summary()
    print()
    # Run causal check on CPU first for strict bitwise determinism, then on GPU if available
    check_causal_mask_leakage(torch.device("cpu"))
    if run_device.type == "cuda":
        check_causal_mask_leakage(run_device)
    check_attention_equivalence(run_device)
    check_overfit_tiny_batch(run_device)