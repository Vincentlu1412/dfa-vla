"""Measurement definitions shared by experiments and the manuscript."""
import time
import numpy as np


def target_attention_mass(attention, footprint_overlap, visual_indices):
    """attention [heads, keys] for a PREDECLARED action query/layer.

    footprint_overlap is [visual_keys], in [0,1], after exactly the same
    crop/resize as the policy. Also return absolute target mass, since a ratio
    conditional on surviving visual tokens can be inflated by pruning.
    This measures direct attention, not causal influence or semantic locality.
    """
    a = np.asarray(attention, dtype=float)
    w = np.asarray(footprint_overlap, dtype=float)
    indices = np.asarray(visual_indices, dtype=int)
    if a.ndim != 2 or indices.ndim != 1 or w.shape != indices.shape:
        raise ValueError("Invalid attention/footprint dimensions")
    if len(set(indices.tolist())) != len(indices) or (indices < 0).any() or (indices >= a.shape[1]).any():
        raise ValueError("Visual key indices must be unique and in range")
    if not np.isfinite(a).all() or not np.isfinite(w).all() or (a < 0).any() or ((w < 0) | (w > 1)).any():
        raise ValueError("Invalid weights")
    if not np.allclose(a.sum(-1), 1, atol=1e-4):
        raise ValueError("Attention must include ALL valid keys and sum to one per head")
    visual = a[:, indices].sum(-1)
    target = (a[:, indices] * w).sum(-1)
    # Aggregate attention over heads before taking the ratio, not a mean of ratios.
    denom = float(visual.mean())
    return {'target_mass_absolute': float(target.mean()), 'visual_mass': denom,
            'target_mass_given_visual': float(target.mean()/denom) if denom > 0 else None}


def measure_callable(fn, *, warmup=10, repeats=50, synchronize=lambda: None):
    if warmup < 0 or repeats < 2:
        raise ValueError("Need nonnegative warmup and >=2 measurements")
    for _ in range(warmup):
        fn()
    synchronize()
    samples = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        fn()
        synchronize()
        samples.append(1000*(time.perf_counter()-start))
    return {'warmup': warmup, 'repeats': repeats, 'samples_ms': samples,
            'median_ms': float(np.median(samples)), 'p95_ms': float(np.percentile(samples,95)),
            'mean_ms': float(np.mean(samples)), 'std_ms': float(np.std(samples,ddof=1)),
            'serial_hz_from_mean': 1000/float(np.mean(samples))}


def parameter_audit(model):
    # named_parameters deduplicates tied/shared weights.
    rows = [{'name':n,'shape':list(p.shape),'count':p.numel(),'trainable':p.requires_grad,
             'dtype':str(p.dtype)} for n,p in model.named_parameters()]
    return {'total':sum(r['count'] for r in rows),
            'trainable':sum(r['count'] for r in rows if r['trainable']), 'parameters':rows}


def expected_qv_lora_parameters(hidden_size, layers, rank):
    """Exact parameter count for rank-r LoRA on square q_proj and v_proj."""
    if min(hidden_size, layers, rank) <= 0:
        raise ValueError("hidden_size, layers and rank must be positive")
    # Each projection has A[r,in] + B[out,r]; q and v occur in every layer.
    return layers * 2 * rank * (hidden_size + hidden_size)
