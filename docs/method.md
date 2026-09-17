# Method

DFA-VLA adds instruction-conditioned, object-centric visual detail to a frozen
Vision-Language-Action backbone, without discarding the global scene
representation that continuous control depends on.

```
                        ┌──────────────────────────────────────────┐
  RGB ──► DINOv2 ──────►│ V_global (196 tokens)   always kept      │──┐
                        └──────────────────────────────────────────┘  │
                                                                      │
       ┌──► SAM automatic masks ──► k ≈ 32 class-agnostic proposals   │
       │                                   │                          │
       └──────────────────────────► crops ─┴─► shared DINOv2 ──► v_local (k)
                                                          │           │
                    instruction ──► attention pool ──► q  │           │
                                                          ▼           │
                                        bilinear score  s_i           │
                                                          │           │
                                                  top-M (M ≈ 4)       │
                                                          │           │
                                                    gate  γ_i ────────┤
                                                                      ▼
                                   [ V_global ; F ; H_text ] ──► Llama-2-7B (frozen + LoRA)
```

## 1. MVSM — multi-scale visual-semantic modeling

A ViT patch grid at 224×224 quantizes the scene into 14×14 cells. Objects that
occupy a small fraction of the frame — thin geometry, distant targets, partially
occluded items — end up sharing a cell with background, and the detail needed to
place a gripper is gone before the language model ever sees it.

MVSM recovers it by re-encoding. For each proposal the masked region is cropped,
resized to the encoder's native 224×224, and passed through the *same* frozen
DINOv2. An object spanning b pixels gets the full patch grid allocated to it
rather than roughly (b/14)² cells of the global grid.

Two implementation details carry the claim:

- **Re-encoding, not RoIAlign.** Pooling from the global feature map cannot
  restore information already destroyed by patch quantization. `RoIAlignMVSM`
  exists as the ablation arm; if it matches, the crop pass is not earning its
  latency.
- **One batched forward.** All k crops go through DINOv2 together. A loop makes
  latency scale with k, which at k = 32 is the difference between a usable
  control loop and an unusable one.

Masked-out pixels are set to the normalization mean rather than to black. Black
is a strong out-of-distribution signal for an encoder trained on natural images.

## 2. DFAF — selecting which detail to add

SAM proposals are class-agnostic: nothing in the segmentation stage knows what
the instruction asked for. DFAF supplies that, downstream.

**The global grid is never filtered.** Selection happens only among proposals.
This matters for two reasons:

1. Continuous 7-DoF regression needs spatial grounding. A policy that sees only
   a handful of patches cannot place a gripper accurately, and a perception
   module whose stated purpose is to *add* fine detail cannot coherently be
   followed by a stage that discards most of it.
2. Ranking must happen within one population. Individual patch embeddings and
   mean-pooled crop embeddings have different norms and statistics; a single
   similarity ranking over their union systematically favours one population
   regardless of task relevance.

**Text query.** A learned single-head attention pool over instruction tokens
produces `q`. A plain mean over "pick up the light bulb and place it on the
brown plate" averages verbs, articles and two distinct objects into one
direction that points at neither.

**Scorer.** A low-rank bilinear form, `s_i = ⟨W_v v_i, W_q q⟩ / √d_s` with
d_s = 256 (≈2M parameters). A parameter-free cosine is cheaper but nothing in it
was ever trained to represent task relevance; these two projections are exactly
what `L_align` shapes. `CosineScorer` is retained as an ablation arm.

**Selection.** Training soft-weights all k proposals with `softmax(s/τ)` and
anneals τ; inference takes a hard top-M. The soft path keeps gradient flowing to
proposals outside the current top-M, so an early bad ranking remains
recoverable — a straight-through estimator on hard top-M does not guarantee
this.

**Gate.** `γ_i = σ(s_i/τ_g)`, supervised as a binary "is this proposal the
target" head. Because it is supervised it can be evaluated on its own
(precision@M, target rank) rather than inferred from a fraction of a point of
downstream success rate.

## 3. Objectives

```
L_total = L_action + w_align · L_align + w_gate · L_gate
```

| Term | Form | Job |
|---|---|---|
| `L_action` | L1 on the 7-DoF action | Control |
| `L_align` | InfoNCE, positive = target proposal, negatives = other proposals in the same image | Shapes the score space the selector ranks in |
| `L_gate` | Weighted BCE against the target indicator | Calibrates the gate; removes the all-zero degenerate solution |

Negatives are drawn from the same image on purpose. Those are the hard
negatives that teach discrimination inside a cluttered scene, which is the
capability being claimed; in-batch negatives from unrelated images are easy and
add little.

Samples where no proposal matches the ground-truth mask are skipped for both
auxiliary losses rather than trained against a wrong positive.

## 4. Supervision source

Both auxiliary losses need one label: which proposal is the task target. For
LIBERO it is recoverable without manual annotation —

1. parse the target object from the BDDL goal predicate,
2. render its instance segmentation mask in robosuite,
3. match against the k SAM proposals by IoU; take the best above a threshold,
   otherwise mark the sample unlabelled.

The same masks provide ground truth for the attention-grounding metric.

## 5. Ablations the design implies

| ID | Configuration | Question |
|---|---|---|
| A0 | Unmodified backbone | Reproduction baseline |
| A1 | + continuous action head | Isolates the action-head change |
| A2 | A1, single vision encoder | Isolates the encoder change |
| A3 | A2 + all k proposals, no selection | Do proposals help at all? |
| A4 | A3 + top-M selection | Contribution of selection |
| A5 | A4 + supervised gate | Contribution of the gate |
| A6 | A5 without global tokens | Cost of discarding the global grid |
| A7 | A5 with cosine scorer + mean-pooled text | Contribution of §2's query and scorer |

A6 is the load-bearing row: it quantifies directly what the global stream is
worth, and it is the configuration a reader will ask about first.

Sweep M ∈ {1, 2, 4, 8, 16, 32} for the accuracy–latency trade-off.
