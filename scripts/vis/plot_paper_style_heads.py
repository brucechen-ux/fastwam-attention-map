import os
import torch
import matplotlib.pyplot as plt


def main():
    raw_path = "outputs/attention_maps/raw/attn_call_0000.pt"
    out_dir = "outputs/attention_maps/paper_style"
    os.makedirs(out_dir, exist_ok=True)

    data = torch.load(raw_path, map_location="cpu")

    if "all_heads" not in data:
        raise RuntimeError("No all_heads found in attn_call_0000.pt")

    all_heads = data["all_heads"].float()   # [H, Q, K]
    num_heads, q_len, k_len = all_heads.shape

    print("all_heads shape:", tuple(all_heads.shape))

    vmax = float(all_heads.max())

    # 1) 总览图：所有 head 拼成网格
    cols = 6
    rows = (num_heads + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for h in range(num_heads):
        ax = axes[h]
        ax.imshow(all_heads[h].numpy(), cmap="Reds", interpolation="nearest", vmin=0, vmax=vmax)
        ax.set_title(f"head {h}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    for i in range(num_heads, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    save_path = os.path.join(out_dir, "attn_call_0000_all_heads_grid.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print("saved", save_path)

    # 2) 每个 head 单独保存
    for h in range(num_heads):
        plt.figure(figsize=(6, 6))
        plt.imshow(all_heads[h].numpy(), cmap="Reds", interpolation="nearest", vmin=0, vmax=vmax)
        plt.title(f"attn_call_0000 head {h}")
        plt.xlabel("Key Tokens")
        plt.ylabel("Query Tokens")
        plt.colorbar()
        plt.tight_layout()
        save_path = os.path.join(out_dir, f"attn_call_0000_head{h:02d}.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print("saved", save_path)


if __name__ == "__main__":
    main()
