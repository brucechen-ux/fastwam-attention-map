import os
import torch
import matplotlib.pyplot as plt


def plot_map(mat, title, save_path):
    plt.figure(figsize=(8, 8))
    plt.imshow(mat.float().numpy(), interpolation="nearest", cmap="Reds", vmin=0)
    plt.title(title)
    plt.xlabel("Key token index")
    plt.ylabel("Query token index")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print("saved", save_path)


def main():
    raw_dir = "outputs/attention_maps/raw"
    out_dir = "outputs/attention_maps/png"
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".pt"))
    print("found", len(files), "attention files")

    for f in files:
        data = torch.load(os.path.join(raw_dir, f), map_location="cpu")
        base = f.replace(".pt", "")

        shape_full = data.get("shape_full", None)
        stride = data.get("stride", None)
        suffix = f"full_shape={shape_full}, stride={stride}"

        plot_map(
            data["head0"],
            f"{base} head0 attention\n{suffix}",
            os.path.join(out_dir, f"{base}_head0.png"),
        )

        plot_map(
            data["mean_heads"],
            f"{base} mean-head attention\n{suffix}",
            os.path.join(out_dir, f"{base}_mean_heads.png"),
        )


if __name__ == "__main__":
    main()
