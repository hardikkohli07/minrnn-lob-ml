"""Forget-gate bias initialisation curves (analogue of paper Figure 5) from results/init/*.json."""
import glob
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = {json.load(open(f))["tag"]: json.load(open(f)) for f in glob.glob("results/init/*.json")}
fig, axs = plt.subplots(3, 2, figsize=(9, 9))
for row, L in enumerate((1, 2, 3)):
    for fb, color, lab in ((0, "C3", "default (PyTorch)"), (3, "C2", "bias += 3")):
        r = next((v for t, v in runs.items() if t.startswith(f"minlstm_L{L}_fb{fb}_")), None)
        if r is None:
            continue
        ep = [h["epoch"] for h in r["history"]]
        axs[row, 0].plot(ep, [h["val_loss"] for h in r["history"]], color=color, label=lab)
        axs[row, 1].plot(ep, [h["val_f1"] for h in r["history"]], color=color, label=lab)
    axs[row, 0].set(title=f"Num Layers = {L}", xlabel="Epoch", ylabel="Val loss")
    axs[row, 1].set(title=f"Num Layers = {L}", xlabel="Epoch", ylabel="Val macro-F1")
    axs[row, 0].legend(); axs[row, 1].legend()
fig.tight_layout()
fig.savefig("results/forget_bias_init.png", dpi=130)
print("saved results/forget_bias_init.png")
