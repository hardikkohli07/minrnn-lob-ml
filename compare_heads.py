"""Validation-only FI-2010 movement/direction experiment. Launch from the repo root."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.tree import DecisionTreeRegressor
from torch import nn
from torch.nn import functional as F

from minrnn.models import LOBModel
from minrnn.protocols import load_fi2010_protocol


def joint_logp(scores):
    move, up = scores.unbind(-1)
    return torch.stack((F.logsigmoid(move) + F.logsigmoid(up), F.logsigmoid(-move),
                        F.logsigmoid(move) + F.logsigmoid(-up)), dim=-1)


def factored_loss(scores, labels, weight):
    moving = labels != 1
    movement = F.binary_cross_entropy_with_logits(scores[:, 0], moving.float())
    direction = F.binary_cross_entropy_with_logits(scores[:, 1], (labels == 0).float(),
                                                   reduction="none")
    return movement + weight * (direction * moving).mean()


class Heads(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        outputs = {"ce": 3, "shared": 2, "separate": 1}[mode]
        self.encoders = nn.ModuleList(
            LOBModel(mixer="mingru", n_features=54, use_mlp=False, n_classes=outputs)
            for _ in range(2 if mode == "separate" else 1))

    def forward(self, x):
        return torch.cat([encoder(x) for encoder in self.encoders], dim=-1)


def metrics(lp, y):
    pred = lp.argmax(1)
    rows = np.arange(len(y))
    moving = y != 1
    log_move = np.logaddexp(lp[:, 0], lp[:, 2])
    per_class = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return dict(nll=float(-lp[rows, y].mean()), macro_f1=float(per_class.mean()),
                mcc=float(matthews_corrcoef(y, pred)), up_f1=float(per_class[0]),
                stationary_f1=float(per_class[1]), down_f1=float(per_class[2]),
                movement_nll=float(-np.where(moving, log_move, lp[:, 1]).mean()),
                direction_nll=float((log_move[moving] - lp[rows[moving], y[moving]]).mean()))


def print_validation(tag, report, epoch=None):
    label = tag if epoch is None else f"{tag} epoch={epoch:02d}/20"
    values = "  ".join(f"{name}={value:.5f}" for name, value in report.items())
    print(f"[validation] {label}  {values}", flush=True)


def neural(train, val, mode, weight, seed, device, out, tag):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = Heads(mode).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    best = None
    for epoch in range(1, 21):
        model.train()
        for x, y in train.batches(256, True, device, generator=order):
            optim.zero_grad()
            raw = model(x)
            loss = F.cross_entropy(raw, y) if mode == "ce" else factored_loss(raw, y, weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        model.eval()
        probs, labels = [], []
        with torch.inference_mode():
            for x, y in val.batches(256, False, device):
                raw = model(x)
                lp = raw.log_softmax(1) if mode == "ce" else joint_logp(raw)
                probs.append(lp.cpu().numpy())
                labels.append(y.cpu().numpy())
        report = metrics(np.concatenate(probs), np.concatenate(labels))
        print_validation(tag, report, epoch)
        if best is None or report["nll"] < best["nll"]:
            best = dict(report, epoch=epoch, parameters=sum(p.numel() for p in model.parameters()))
            tmp = out.with_suffix(".pt.tmp")
            torch.save(dict(model=model.state_dict(), mode=mode, weight=weight, seed=seed), tmp)
            os.replace(tmp, out.with_suffix(".pt"))
        elif epoch - best["epoch"] >= 5:
            break
    return best


def tree_inputs(split, indices):
    # F3 already includes causal rolling features. Use the window endpoint for cheap trees.
    return split.windows[indices, :, -1].numpy(), split.labels[indices].numpy()


def shared_boost(x, y, xv, weight, seed):
    # Each depth-three tree uses common splits and fits two gradient residuals per leaf.
    move = y != 1
    targets = np.column_stack((move, y == 0))
    prior = np.array([move.mean(), (y[move] == 0).mean()]).clip(1e-6, 1-1e-6)
    base = np.log(prior / (1-prior))
    train_scores = np.tile(base, (len(y), 1))
    val_scores = np.tile(base, (len(xv), 1))
    for step in range(100):
        residual = targets - 1 / (1 + np.exp(-train_scores))
        residual[:, 1] *= weight * move
        tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=32, random_state=seed+step)
        tree.fit(x, residual)
        train_scores += .15 * tree.predict(x)
        val_scores += .15 * tree.predict(xv)
    return joint_logp(torch.from_numpy(val_scores)).numpy()


def trees(train, val, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(train.index.numpy(), min(40000, len(train)), replace=False)
    x, y = tree_inputs(train, ids)
    xv, yv = tree_inputs(val, val.index)

    def fit(values, targets):
        return HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8, early_stopping=False,
                                              random_state=seed).fit(values, targets)

    yield "gbt_ce", metrics(torch.from_numpy(fit(x, y).decision_function(xv)).log_softmax(1).numpy(), yv)
    moving = y != 1
    m = fit(x, moving).decision_function(xv)
    d = fit(x[moving], y[moving] == 0).decision_function(xv)
    lp = joint_logp(torch.from_numpy(np.column_stack((m, d)))).numpy()
    yield "gbt_separate", metrics(lp, yv)
    for weight in (1, 2, 4):
        yield f"gbt_shared_l{weight}", metrics(shared_boost(x, y, xv, weight, seed), yv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--family", choices=["all", "gbt", "mingru"], default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-dir", type=Path, default=Path("data/fi2010"))
    parser.add_argument("--day-segments", type=Path, default=Path("data_official/day_segments.json"))
    args = parser.parse_args()
    directory = args.out / f"seed{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Loading FI-2010 from {args.data_dir}", flush=True)
    segments = json.loads(args.day_segments.read_text())["segments"]
    train, val, _, _ = load_fi2010_protocol(args.data_dir, horizon=10, T=100,
        protocol="days6_7_8-10", purge="conservative", day_segments=segments,
        label_alignment="forward", feature_set="f3")
    print(f"Training rows: {len(train):,} | validation rows: {len(val):,}", flush=True)
    def save(tag, result):
        path = directory / f"{tag}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(tag=tag, seed=args.seed, train_rows=len(train),
                                       val_rows=len(val), **result), indent=2))
        os.replace(tmp, path)

    if args.family != "mingru" and not all((directory / f"{tag}.json").exists() for tag in
            ("gbt_ce", "gbt_separate", "gbt_shared_l1", "gbt_shared_l2", "gbt_shared_l4")):
        print("Running GBT baselines", flush=True)
        for tag, report in trees(train, val, args.seed):
            print_validation(tag, report)
            save(tag, report)
    if args.family != "gbt":
        for mode in ("ce", "shared", "separate"):
            for weight in ((1,) if mode == "ce" else (1, 2, 4)):
                tag = "mingru_ce" if mode == "ce" else f"mingru_{mode}_l{weight}"
                path = directory / f"{tag}.json"
                if not path.exists():
                    print(f"Running {tag} on {args.device}", flush=True)
                    save(tag, neural(train, val, mode, weight, args.seed, args.device, path, tag))
                else:
                    print(f"Skipping completed run {tag}", flush=True)
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    with (directory / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in reports))))
        writer.writeheader()
        writer.writerows(reports)


if __name__ == "__main__":
    main()
