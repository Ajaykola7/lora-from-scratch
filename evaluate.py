"""Put the fine-tuning runs side by side and run the checks that need the saved weights.

    python3 evaluate.py

Reads results/tune_*.json and weights/base.pt, full.pt, lora-8.pt and shout-lora-8.pt. Writes results/evaluation.json:
the base model's own scores, every run, what merging an adapter changes, how low the rank of full fine-tuning's
change is, and what happens when two adapters are added to the same model.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

import finetune
from lora import adapters, data, dialect
from lora.model import load
from train_base import pick_device

ROOT = pathlib.Path(__file__).resolve().parent
RANKS = (1, 2, 4, 8, 16, 32, 64)


def with_adapter(name, device, rank=8):
    """The base model with a saved adapter beside its weights."""
    model = load(ROOT / "weights/base.pt", device)[0]
    adapters.add_lora(model, rank)
    adapters.load_adapter_state(model, torch.load(ROOT / f"weights/{name}.pt", map_location="cpu", weights_only=True)["state"])
    return model.eval()


@torch.no_grad()
def speed(model, device, rows=16, repeats=20):
    """Tokens a second through the model, forward only."""
    x = torch.randint(0, model.config.vocab, (rows, model.config.context), generator=torch.Generator().manual_seed(0)).to(device)
    model(x)[0].sum().item()
    begin = time.perf_counter()
    for _ in range(repeats):
        model(x)[0].sum().item()                                          # .item() waits for the device to finish
    return repeats * x.numel() / (time.perf_counter() - begin)


def merging(device):
    """Outputs and speed with the adapter beside the weights and merged into them."""
    model, base = with_adapter("lora-8", device), load(ROOT / "weights/base.pt", device)[0]
    x = torch.randint(0, model.config.vocab, (8, 64), generator=torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad():
        apart = model(x)[0].cpu()                                         # compared on the CPU, where the largest value is exact
        apart_speed = speed(model, device)
        adapters.merge(model)
        merged = model(x)[0].cpu()
    return {"largest_change_in_a_logit": float((apart - merged).abs().max()), "largest_logit": float(apart.abs().max()),
            "tokens_per_second": {"base": speed(base, device), "adapter beside the weights": apart_speed, "adapter merged": speed(model, device)},
            "bytes": {"base model": (ROOT / "weights/base.pt").stat().st_size, "adapter": (ROOT / "weights/lora-8.pt").stat().st_size}}


def rank_of_the_change():
    """How much of what full fine-tuning changed in each weight lies in its top few directions."""
    before = torch.load(ROOT / "weights/base.pt", map_location="cpu", weights_only=True)["state"]
    after = torch.load(ROOT / "weights/full.pt", map_location="cpu", weights_only=True)["state"]
    values = adapters.singular_values(before, after)
    energy = {name: (s ** 2).cumsum(0) / (s ** 2).sum() for name, s in values.items()}
    return {"share_of_change_in_top_directions": {str(r): float(np.mean([e[min(r, len(e)) - 1].item() for e in energy.values()])) for r in RANKS},
            "lowest_and_highest_share_at_rank_8": [float(min(e[7].item() for e in energy.values())), float(max(e[7].item() for e in energy.values()))],
            "directions_for_90_percent": float(np.mean([int((e < 0.9).sum()) + 1 for e in energy.values()])),
            "directions_in_all": float(np.mean([len(e) for e in energy.values()])), "matrices": len(values)}


def both_dialects(tokenizer, root, words, device, characters=300_000):
    """One base model, two adapters: each alone, and both added together, on text in both dialects at once."""
    with open(pathlib.Path(root) / "download/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8") as f:
        english = f.read(characters)
    english = english[:english.rfind(dialect.END) + len(dialect.END)]
    texts = {"English": english, "Pig Latin": dialect.pig_latin(english), "shouted": dialect.shout(english), "shouted Pig Latin": dialect.shout(dialect.pig_latin(english))}
    held = {name: np.array(tokenizer.encode(text), np.uint16) for name, text in texts.items()}
    out = {}
    for label, names in (("base model", ()), ("Pig Latin adapter", ("lora-8",)), ("shouting adapter", ("shout-lora-8",)), ("both adapters added", ("lora-8", "shout-lora-8"))):
        model = load(ROOT / "weights/base.pt", device)[0]
        for name in names:                                                # merge each adapter into the weights in turn
            adapters.add_lora(model, 8)
            adapters.load_adapter_state(model, torch.load(ROOT / f"weights/{name}.pt", map_location="cpu", weights_only=True)["state"])
            adapters.remove_lora(model, keep=True)
        written = "\n".join(finetune.samples(model, tokenizer, 64, 120, device))
        out[label] = {"loss": {name: data.loss_on(model, tokens, 10, model.config.context, device) for name, tokens in held.items()},
                      "pig_latin_words": dialect.share_pig_latin(written, words), "capital_letters": dialect.share_shouted(written)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    missing = [name for name in ("base", *finetune.SAVED) if not (ROOT / f"weights/{name}.pt").exists()]
    if missing:
        parser.error(f"no saved weights for: {', '.join(missing)}. Train them first: python3 train_base.py for base, "
                     "python3 finetune.py --run NAME for each of the others.")
    device = pick_device()
    tokenizer, folder = data.prepare(arguments.data, rewrites=("piglatin", "shout"))
    words = finetune.english_words(arguments.data)
    base = load(ROOT / "weights/base.pt", device)[0]
    results = {"base": {"parameters": sum(p.numel() for p in base.parameters()), **finetune.score(base, tokenizer, folder, "piglatin", words, device)},
               "base_on_shouting": finetune.score(base, tokenizer, folder, "shout", words, device), "runs": {}, "search": {}}
    for path in sorted((ROOT / "results").glob("tune_*.json")):
        record = json.loads(path.read_text())
        record.pop("history")
        tag = path.stem[len("tune_"):]
        results["search" if tag.startswith("search-") else "runs"][tag] = record
    print(f"base: Pig Latin loss {results['base']['loss']:.3f}, English {results['base']['english_loss']:.3f}, follows the dialect "
          f"{100 * results['base']['follows_dialect']:.1f}%")
    for tag, r in results["runs"].items():
        print(f"{tag}: {r['trained']:,} trained ({100 * r['trained'] / r['parameters']:.2f}%), loss {r['loss']:.3f}, English {r['english_loss']:.3f}, "
              f"follows the dialect {100 * r['follows_dialect']:.1f}%, {r['minutes']:.1f} min")
    results["merging"] = merging(device)
    results["rank_of_full_fine_tuning"] = rank_of_the_change()
    results["two_adapters"] = both_dialects(tokenizer, arguments.data, words, device)
    print("merging:", json.dumps(results["merging"]))
    print("rank of the change:", json.dumps(results["rank_of_full_fine_tuning"]))
    for label, row in results["two_adapters"].items():
        print(f"{label}: " + ", ".join(f"{k} {v:.3f}" for k, v in row["loss"].items()) + f"; writes {100 * row['pig_latin_words']:.0f}% Pig Latin words, "
              f"{100 * row['capital_letters']:.0f}% capitals")
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
