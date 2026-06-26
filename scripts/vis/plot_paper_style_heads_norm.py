import os
import torch
import matplotlib.pyplot as plt


def main():
    raw_path = "outputs/attention_maps/raw/attn_call_0000.pt"
    out_dir = "outputs/attention_maps/paper_style_norm"
    os.makedirs(out_dir, exist_ok=True)

    data = torch.load(raw_path, map_location="cpu")
    all_heads = data["all_heads"].float()  # [H, Q, K]

    num_heads, q_len, k_len = all_heads.shape
    print("all_heads shape:", tuple(all_heads.shape))

    cols = 6
    rows = (num_heads + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for h in range(num_heads):
        ax = axes[h]
        mat = all_heads[h]

        # 每个 head 单独色阶，更容易看该 head 自己的 pattern
        vmax = torch.quantile(mat.flatten(), 0.995).item()
        if vmax <= 0:
            vmax = mat.max().item()
        if vmax <= 0:
            vmax = 1.0

        ax.imshow(
            mat.numpy(),
            cmap="Reds",
            interpolation="nearest",
            vmin=0,
            vmax=vmax,
        )
        ax.set_title(f"head {h}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for i in range(num_heads, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    save_path = os.path.join(out_dir, "attn_call_0000_all_heads_grid_norm.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print("saved", save_path)

    # 每个 head 单独保存
    for h in range(num_heads):
        mat = all_heads[h]
        vmax = torch.quantile(mat.flatten(), 0.995).item()
        if vmax <= 0:
            vmax = mat.max().item()
        if vmax <= 0:
            vmax = 1.0

        plt.figure(figsize=(6, 6))
        plt.imshow(mat.numpy(), cmap="Reds", interpolation="nearest", vmin=0, vmax=vmax)
        plt.title(f"attn_call_0000 head {h} per-head normalized")
        plt.xlabel("Key Tokens")
        plt.ylabel("Query Tokens")
        plt.colorbar()
        plt.tight_layout()
        save_path = os.path.join(out_dir, f"attn_call_0000_head{h:02d}_norm.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print("saved", save_path)


if __name__ == "__main__":
    main()
