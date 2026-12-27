# lora-from-scratch

Teaching a trained language model something new by training a few percent of its weights or fewer. LoRA is written
from scratch in PyTorch and compared, on equal terms, with full fine-tuning and three simpler ways of training only
part of a model, on a task with an exact right answer: a GPT that writes English stories is taught to write them in
Pig Latin.

LoRA with rank 8 trains 3.6% of the model's values and takes the loss on held-out Pig Latin from 7.77 to 1.36, where
training everything reaches 0.92. Rank 64 reaches 1.16 with 29% of the values. The gap has a measurable cause: the
change that full fine-tuning makes to a weight is not low-rank here, its 8 strongest directions holding 18% of it.
With little text the order turns round: on 1% of the text LoRA reaches 1.60 and full fine-tuning 2.25. Merging the
adapter into the weights changes no output and gives back the base model's speed; kept apart it is a file of 0.85 MB
beside a model of 23 MB. Two things did not work as hoped, and are measured too: a scale that grows with the rank
needs its learning rate chosen again at high rank, and two adapters trained apart do not add up to both skills.

## Results

![Loss on held-out Pig Latin against values trained for every method; loss on plain English afterwards; loss with
less text to learn from; and how much of full fine-tuning's change lies in its strongest directions](docs/overview.png)

Every run takes the same 800 steps on the same 26.7 million tokens of stories rewritten in Pig Latin. *Pig Latin
loss* is on held-out stories. *Words in Pig Latin* is the share of the words a model then writes that are the Pig
Latin of an English word.

| Method | Values trained | Share | Pig Latin loss | Words in Pig Latin | English loss afterwards |
|---|---|---|---|---|---|
| Before fine-tuning | | | 7.767 | 1.4% | 1.635 |
| Everything | 5,795,072 | 100% | **0.924** | 98.6% | 13.81 |
| The last two blocks | 1,582,336 | 27.3% | 1.193 | 95.2% | 7.38 |
| The token embeddings | 1,048,576 | 18.1% | 1.392 | 93.4% | 9.76 |
| The normalisation gains | 3,328 | 0.06% | 2.618 | 65.3% | 10.43 |
| LoRA rank 8 on every layer | 209,664 | 3.6% | 1.359 | 94.7% | 8.74 |
| LoRA rank 8 on attention only | 73,728 | 1.3% | 1.764 | 87.3% | 7.53 |

**Rank.** The Pig Latin loss with alpha held at 16, and with alpha at twice the rank:

| Rank | Values trained | Share | Alpha 16 | Alpha twice the rank |
|---|---|---|---|---|
| 1 | 26,208 | 0.45% | 1.923 | 1.967 |
| 2 | 52,416 | 0.90% | 1.696 | 1.704 |
| 4 | 104,832 | 1.8% | 1.502 | 1.507 |
| 8 | 209,664 | 3.6% | 1.359 | the same run |
| 16 | 419,328 | 7.2% | 1.255 | 1.266 |
| 32 | 838,656 | 14.5% | 1.194 | 1.235 |
| 64 | 1,677,312 | 28.9% | 1.161 | 2.429, and 1.144 at a quarter of the learning rate |

**Less text.** The same 800 steps on a part of the text:

| Share of the text | Tokens | Everything | LoRA rank 8 |
|---|---|---|---|
| 100% | 26.7 million | **0.924** | 1.359 |
| 10% | 2.67 million | **0.956** | 1.375 |
| 1% | 267 thousand | 2.248 | **1.602** |
| 0.1% | 26.7 thousand | 4.433 | **3.494** |

**Two adapters on one model.** Loss on the same held-out stories written four ways, and what the model writes:

| Model | English | Pig Latin | Capitals | Pig Latin in capitals | Words in Pig Latin | Letters in capitals |
|---|---|---|---|---|---|---|
| Base model | 1.616 | 7.720 | 6.308 | 6.019 | 1.4% | 4.5% |
| With the Pig Latin adapter | 8.731 | **1.401** | 8.321 | 6.157 | 94.7% | 2.7% |
| With the capitals adapter | 7.578 | 11.334 | **1.169** | 4.223 | 1.8% | 99.8% |
| With both added | 9.617 | 6.410 | 4.066 | 4.961 | 0.2% | 81.7% |

- **A small adapter gets most of the way.** Rank 8 on every layer closes 94% of the distance between the untouched
  model and full fine-tuning while training 3.6% of the values, and 94.7% of the words it writes are Pig Latin.
- **The rest has a cause.** LoRA assumes the change a weight needs is low-rank. Full fine-tuning's own change is
  not, here: the strongest direction of each weight's change holds 3.7% of it, the strongest 8 hold 17.9% (between
  12% and 38% depending on the weight) and the strongest 64 hold 70.9%. It takes 122 of 256 directions, on
  average, to hold 90%. Pig Latin rewrites every word, which is a broad change.
- **Rank buys accuracy steadily:** 1.92, 1.36 and 1.16 at ranks 1, 8 and 64. At rank 64 LoRA trains about as many
  values as the last two blocks hold and does about as well as training those, 1.16 against 1.19.
- **Where the adapters go matters.** Rank 8 on the attention layers alone reaches 1.76; adding the feed-forward
  layers brings it to 1.36.
- **With little text, fewer values win.** On 1% of the text, which these 800 steps read 25 times over, LoRA reaches
  1.60 and full fine-tuning 2.25; on 0.1% it is 3.49 against 4.43. With all of it, or a tenth, full fine-tuning is
  ahead.
- **Merging is exact and costs nothing.** The largest change in any logit after merging is 0.00002, on logits as
  large as 20.6. In forward passes on the laptop's GPU the model runs at 122,226 tokens a second untouched, 86,243
  with the adapter beside its weights and 120,812 with it merged. The adapter is a file of 853,229 bytes; the model
  is 23,191,369.
- **Alpha and the learning rate are one setting, not two.** With alpha at twice the rank the scale stays at 2, the
  step each update takes grows with the rank, and at rank 64 the learning rate chosen at rank 8 is too large: the
  loss ends at 2.43. A quarter of that learning rate gives 1.14, the best LoRA run here. With alpha held at 16 one
  learning rate serves every rank.
- **Every method leaves the model unable to write English.** The English loss goes from 1.64 to between 7.4 and
  13.8, with full fine-tuning the highest. That is what the model was asked to do. The difference is what can be
  undone: taking an adapter off gives back exactly the model there was before, which a test checks, and the fully
  fine-tuned model is a second copy.
- **Two adapters do not add up to two skills.** Each adapter alone does its job, 1.40 on Pig Latin and 1.17 on
  capitals. Added to the same model they reach 4.96 on Pig Latin in capitals, better than the base model's 6.02
  and far from either alone, and the model writes capitals but almost no Pig Latin. Adapters trained apart were
  each fitted to the base model, not to one another.

Training the base model took 24 minutes on the laptop's GPU and each fine-tuning run 2 to 5 minutes. The evaluation
took under a minute.

## How it works

1. **The base model** ([`train_base.py`](train_base.py)) is a GPT of 5.8 million parameters trained here on
   TinyStories, short stories in simple English.
2. **The new skill** ([`lora/dialect.py`](lora/dialect.py)). Pig Latin moves the consonants a word starts with to
   its end and adds "ay": "Once upon a time" becomes "Onceway uponway away imetay". It is an exact rule, so whether
   a generated word obeys it can be checked by undoing the rule and looking the word up, with no judge. The
   fine-tuning text is stories the base model never saw, rewritten word by word. A second rewrite, the same text in
   capitals, is used to test two adapters together.
3. **LoRA** ([`lora/adapters.py`](lora/adapters.py); Hu et al., 2021). Every weight matrix W stays frozen. Beside it
   two small matrices are trained, A and B, and the layer computes `x W + scale * x A B`, where the scale is a
   chosen number, alpha, divided by the rank. With rank 8, A and B hold 4 to 6% as many numbers as W. B starts at
   zero, so training starts from the unchanged model. Afterwards the product can be added into W, which leaves a
   model of the original shape and speed, or kept as a small file.
4. **What it is compared with** ([`finetune.py`](finetune.py)): training everything; only the last two blocks; only
   the gains of the normalisation layers; only the token embeddings. Every run takes the same 800 steps on the same
   text. Each method's learning rate was chosen from four or five values, about a factor of three apart, on one half
   of the held-out stories, and the numbers above are from the other half.
5. **Checks on the trained adapters** ([`evaluate.py`](evaluate.py)): that merging changes no output; how low the
   rank of full fine-tuning's own change is; and what happens when the adapters for two dialects are both added to
   one model.

## Limits

- **A small model and a mechanical task.** Pig Latin was chosen because it can be scored exactly, not because it is
  hard in the way real fine-tuning tasks are.
- **One base model, one seed per run.**
- **The same number of steps for every method.** Full fine-tuning and LoRA may each have a different best length.
- **LoRA's learning rate was chosen at rank 8** and used for every rank; the results show where that fails.
- **Learning rates from four or five values each,** about a factor of three apart, not a fine search.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train_base.py                    # the base model
python3 finetune.py --run full           # evaluate.py needs the saved weights of these three runs
python3 finetune.py --run lora-8
python3 finetune.py --run shout-lora-8   # every other run is listed at the top of finetune.py
python3 evaluate.py                      # every run side by side, and the checks on the adapters
python3 scripts/plot.py
```

## Tests

22 tests. Dialects: Pig Latin word by word and undoing it; text keeping everything that is not a letter; scoring a
text. Data: the tokenizer; cutting a file at story boundaries and skipping its start; batches and repeatable losses.
The model: the future is hidden; saving. Adapters: a new adapter changing nothing; counts and what is trained; a
training step moving only the adapters; the update having the rank and scale asked for; merging giving the same
outputs and being undone; removing; an adapter file holding only the adapter; two adapters not sharing a layer; the
other methods choosing what they say; the singular values of a known change. Fine-tuning: every run being
buildable; a rank-4 adapter teaching a small model a new pattern, and the model being its old self without it;
generated stories and their score; the schedule.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. LoRA is from Hu et al.,
"LoRA: Low-Rank Adaptation of Large Language Models" (2021).
