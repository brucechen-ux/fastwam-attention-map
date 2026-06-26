# FastWAM Attention Map Visualization

This experiment visualizes attention maps from FastWAM during LIBERO rollout inference.

## What was done

- Hooked `flash_attention` in `src/fastwam/models/wan22/wan_video_dit.py`.
- Dumped attention weights from the first captured attention call during rollout.
- Saved per-head attention tensor with shape `[24, 98, 98]`.
- Verified attention validity:
  - no NaN / Inf
  - row-wise softmax sums are approximately 1
  - `head0` and `mean_heads` are consistent with `all_heads`
- Plotted:
  - mean-head attention map
  - per-head attention maps
  - all-heads grid
  - per-head normalized visualization

## Main files

- Attention hook:
  - `src/fastwam/models/wan22/wan_video_dit.py`

- LIBERO environment cleanup patch:
  - `experiments/libero/eval_libero_single.py`

- Visualization scripts:
  - `scripts/vis/plot_dumped_attention.py`
  - `scripts/vis/plot_paper_style_heads.py`
  - `scripts/vis/plot_paper_style_heads_norm.py`

## Notes

The current visualization is from the first captured `flash_attention` call during inference. It is a runtime attention-call index, not yet explicitly annotated with model layer index.
