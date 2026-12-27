"""TinyStories (Eldan and Li, 2023), tokenised once and kept as 16-bit token files next to the download: the plain
English stories the base model learns from, and the same stories rewritten in the new dialect for fine-tuning."""

from __future__ import annotations

import pathlib
from multiprocessing import Pool

import numpy as np
import torch

from . import dialect
from .tokenizer import END, Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "datasets/tinystories"
VOCAB = 4096
TOKENIZER_TEXT = 40_000_000             # characters of the training file the tokenizer learns from
TRAIN_TEXT = 400_000_000                # characters of the training file tokenised for the base model (about 18%)
TUNE_SKIP = 400_000_000                 # the fine-tuning stories start here, after everything the base model saw
TUNE_TEXT = 40_000_000                  # characters of stories rewritten for fine-tuning

_worker = None
_rewrite = None


def _start(path, rewrite):
    global _worker, _rewrite
    _worker, _rewrite = Tokenizer.load(path), rewrite


def _encode(text):
    if _rewrite is not None:
        text = dialect.REWRITES[_rewrite](text)
    return np.array(_worker.encode(text), np.uint16)


def chunks(path, limit, size=4_000_000, skip=0):
    """Pieces of the file that end at a story boundary, up to `limit` characters, after the first `skip` characters."""
    done, rest = 0, ""
    with open(path, encoding="utf-8") as f:
        left = skip
        while left > 0:                                                   # read past the skipped part in pieces
            left -= len(f.read(min(size, left))) or left
        if skip:
            rest = None                                                   # drop the story the skip landed in
        while done < limit:
            block = f.read(min(size, limit - done))
            if not block:
                break
            done += len(block)
            if rest is None:
                cut = block.find(END)
                if cut < 0:
                    continue
                block, rest = block[cut + len(END):], ""
            text = rest + block
            cut = text.rfind(END)
            if cut < 0:
                rest = text
                continue
            rest = text[cut + len(END):]
            yield text[:cut + len(END)]
    if rest and rest.strip() and done < limit:
        yield rest


def _tokenise(source, target, vocab_path, limit, processes, skip=0, rewrite=None):
    if target.exists():
        return
    partial = target.with_suffix(".partial")
    with Pool(processes, initializer=_start, initargs=(str(vocab_path), rewrite)) as pool, open(partial, "wb") as out:
        for ids in pool.imap(_encode, chunks(source, limit, skip=skip)):
            ids.tofile(out)
    partial.rename(target)


def prepare(root=DATA, processes=8, rewrites=()):
    """Train the tokenizer and tokenise the data unless that was done before. Returns (tokenizer, folder).
    For each name in `rewrites` it also writes tune-<name>.bin and valid-<name>.bin, the rewritten stories."""
    root = pathlib.Path(root)
    folder = root / "cache-lora"
    folder.mkdir(exist_ok=True)
    source = {"train": root / "download/TinyStoriesV2-GPT4-train.txt", "valid": root / "download/TinyStoriesV2-GPT4-valid.txt"}
    vocab_path = folder / f"tokenizer_{VOCAB}.json"
    if not vocab_path.exists():
        with open(source["train"], encoding="utf-8") as f:
            Tokenizer.train(f.read(TOKENIZER_TEXT), VOCAB).save(vocab_path)
    _tokenise(source["train"], folder / "train.bin", vocab_path, TRAIN_TEXT, processes)
    _tokenise(source["valid"], folder / "valid.bin", vocab_path, 10 ** 12, processes)
    for name in rewrites:
        _tokenise(source["train"], folder / f"tune-{name}.bin", vocab_path, TUNE_TEXT, processes, skip=TUNE_SKIP, rewrite=name)
        _tokenise(source["valid"], folder / f"valid-{name}.bin", vocab_path, 10 ** 12, processes, rewrite=name)
    return Tokenizer.load(vocab_path), folder


def tokens(folder, name):
    return np.memmap(pathlib.Path(folder) / f"{name}.bin", np.uint16, "r")


def batch(data, size, context, generator, device):
    """Random windows of context + 1 tokens: inputs and the next token at every position."""
    start = torch.randint(0, len(data) - context - 1, (size,), generator=generator).numpy()
    rows = torch.from_numpy(np.stack([data[s:s + context + 1].astype(np.int64) for s in start]))
    return rows[:, :-1].to(device), rows[:, 1:].to(device)


@torch.no_grad()
def loss_on(model, data, batches, context, device, size=16):
    """Mean cross-entropy over the first batches * size * context tokens of `data`, the same windows every time."""
    was_training = model.training
    model.eval()
    losses = []
    for k in range(batches):
        starts = range(k * size * context, (k + 1) * size * context, context)
        rows = torch.from_numpy(np.stack([data[s:s + context + 1].astype(np.int64) for s in starts]))
        losses.append(model(rows[:, :-1].to(device), rows[:, 1:].to(device))[1].item())
    model.train(was_training)
    return float(np.mean(losses))
