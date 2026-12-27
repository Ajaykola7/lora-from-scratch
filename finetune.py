"""Fine-tune the base model to write a dialect, with one of the methods compared here, and score the result.

    python3 finetune.py --run lora-8
    python3 finetune.py --run full --lr 1e-4 --tag full-lr1e-4      # one point of a learning-rate search

Runs: full, top-2, norms, embeddings, lora-1 ... lora-64, lora-8-attention, lora-<rank>-alpha16 (a fixed alpha in place
of one that grows with the rank), lora-64-slow (rank 64 at a quarter of the learning rate), the same with less data
(full-10pct, lora-8-1pct, ...), and shout-lora-8 for the second dialect. Every run takes the same number of steps.
Writes results/tune_<tag>.json and, for the runs that are analysed later, weights/<tag>.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch

from lora import adapters, data, dialect
from lora.model import load
from train_base import pick_device

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = {
    "full": dict(method="full", lr=3e-3),
    "top-2": dict(method="top", lr=3e-3),
    "norms": dict(method="norms", lr=3e-1),
    "embeddings": dict(method="embeddings", lr=1e-2),
    "lora-8-attention": dict(method="lora", rank=8, targets=adapters.ATTENTION, lr=1e-2),
    "shout-lora-8": dict(method="lora", rank=8, lr=1e-2, dialect="shout"),
}
RUNS.update({f"lora-{r}": dict(method="lora", rank=r, lr=1e-2) for r in (1, 2, 4, 8, 16, 32, 64)})
RUNS.update({f"lora-{r}-alpha16": dict(method="lora", rank=r, alpha=16, lr=1e-2) for r in (1, 2, 4, 16, 32, 64)})   # scale 16 / rank
RUNS["lora-64-slow"] = dict(method="lora", rank=64, lr=2.5e-3)                                # alpha 128 again, a quarter of the learning rate
for _share, _label in ((0.1, "10pct"), (0.01, "1pct"), (0.001, "01pct")):
    RUNS[f"full-{_label}"] = dict(RUNS["full"], share=_share)
    RUNS[f"lora-8-{_label}"] = dict(RUNS["lora-8"], share=_share)
SAVED = ("full", "lora-8", "shout-lora-8")                       # runs whose weights the evaluation needs


def prepare_model(model, method, rank=8, alpha=None, targets=adapters.EVERY, **_):
    """Make the model ready for one method. Returns the number of values that will be trained."""
    if method == "lora":
        adapters.add_lora(model, rank, alpha, targets)
        return adapters.trainable(model)
    return adapters.select(model, method)


def learning_rate(step, steps, peak, warmup=50):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


def fit(model, tune, steps, batch, lr, device, generator, report=None):
    """Train whatever in the model has requires_grad set. Returns the training loss every 50 steps."""
    chosen = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(chosen, lr, betas=(0.9, 0.95), weight_decay=0.0)
    context, history = model.config.context, []
    model.train()
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, steps, lr)
        x, y = data.batch(tune, batch, context, generator, device)
        loss = model(x, y)[1]
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"the loss is not finite at step {step + 1}")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(chosen, 1.0)
        optimiser.step()
        if (step + 1) % 50 == 0 or step + 1 == steps:
            history.append({"step": step + 1, "loss": loss.item()})
            if report and ((step + 1) % 200 == 0 or step + 1 == steps):
                report(history[-1])
    model.eval()
    return history


@torch.no_grad()
def samples(model, tokenizer, count, length, device, seed=0):
    """`count` stories of up to `length` tokens, each started from the end-of-story token."""
    start = torch.full((count, 1), tokenizer.end, dtype=torch.long, device=device)
    out = model.generate(start, length, generator=torch.Generator().manual_seed(seed), end=None)
    return [tokenizer.decode(row[1:].tolist()).split(dialect.END)[0] for row in out]


def follows(texts, name, words):
    """How much of the generated text obeys the dialect: the share of Pig Latin words, or of capital letters."""
    joined = "\n".join(texts)
    return dialect.share_pig_latin(joined, words) if name == "piglatin" else dialect.share_shouted(joined)


def english_words(root, characters=5_000_000):
    with open(pathlib.Path(root) / "download/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8") as f:
        return dialect.vocabulary(f.read(characters))


def score(model, tokenizer, folder, name, words, device, batches=20):
    """Losses on held-out text and how well generated text follows the dialect. The dialect's validation stories
    are split in two: the first half is for choosing settings, the second is the one reported."""
    context = model.config.context
    held = data.tokens(folder, f"valid-{name}")
    half = len(held) // 2
    return {"loss_choosing": data.loss_on(model, held[:half], batches, context, device),
            "loss": data.loss_on(model, held[half:], batches, context, device),
            "english_loss": data.loss_on(model, data.tokens(folder, "valid"), batches, context, device),
            "follows_dialect": follows(samples(model, tokenizer, 64, 120, device), name, words)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, required=True)
    parser.add_argument("--tag", help="name of the result file; default: the run's name")
    parser.add_argument("--lr", type=float, help="override the run's learning rate")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    settings = dict(RUNS[arguments.run])
    name, share, tag = settings.pop("dialect", "piglatin"), settings.pop("share", 1.0), arguments.tag or arguments.run
    lr = arguments.lr or settings.pop("lr")
    device = pick_device()
    tokenizer, folder = data.prepare(arguments.data, rewrites=("piglatin", "shout"))
    tune = data.tokens(folder, f"tune-{name}")
    tune = tune[:max(int(share * len(tune)), 2 * 257)]
    torch.manual_seed(0)
    model = load(ROOT / "weights/base.pt", device)[0]
    total = sum(p.numel() for p in model.parameters())
    chosen = prepare_model(model, **settings)
    print(f"{tag}: {chosen:,} of {total:,} values trained ({100 * chosen / total:.2f}%), {len(tune) / 1e6:.2f}M tokens of {name}, lr {lr}", flush=True)
    begin = time.time()
    history = fit(model, tune, arguments.steps, arguments.batch, lr, device, torch.Generator().manual_seed(0),
                  report=lambda row: print(f"  step {row['step']}  loss {row['loss']:.3f}  {(time.time() - begin) / 60:.1f} min", flush=True))
    minutes = (time.time() - begin) / 60
    result = {"run": arguments.run, "method": RUNS[arguments.run]["method"], "dialect": name, "share_of_data": share, "tokens_of_data": len(tune),
              "lr": lr, "steps": arguments.steps, "batch": arguments.batch, "trained": chosen, "parameters": total, "minutes": minutes,
              **{k: v for k, v in settings.items() if k in ("rank", "alpha")}, **score(model, tokenizer, folder, name, english_words(arguments.data), device),
              "history": history}
    for folder_name in ("weights", "results"):
        (ROOT / folder_name).mkdir(exist_ok=True)
    (ROOT / f"results/tune_{tag}.json").write_text(json.dumps(result, indent=1) + "\n")
    if tag in SAVED:
        state = adapters.adapter_state(model) if result["method"] == "lora" else {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save({"run": arguments.run, "state": state}, ROOT / f"weights/{tag}.pt")
    print(f"{tag}: loss {result['loss']:.3f} (base English {result['english_loss']:.3f}), follows the dialect {100 * result['follows_dialect']:.1f}%, "
          f"{minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
