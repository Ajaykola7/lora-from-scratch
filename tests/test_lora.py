import pathlib
import tempfile
import unittest

import numpy as np
import torch

import finetune
from lora import adapters, data, dialect
from lora.model import GPT, Config, load, save
from lora.tokenizer import END, Tokenizer

SMALL = Config(vocab=40, width=32, layers=2, heads=4, context=24, hidden=48)


def small(seed=0):
    torch.manual_seed(seed)
    return GPT(SMALL).eval()


def randomise(model, seed=1):
    """Give every adapter's B something other than zero, as training would."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in adapters.adapters(model).values():
            module.B.copy_(0.1 * torch.randn(module.B.shape, generator=g))


class Dialects(unittest.TestCase):
    def test_pig_latin_words(self):
        for english, pig in (("string", "ingstray"), ("apple", "appleway"), ("queen", "eenquay"), ("my", "ymay"), ("yes", "esyay"),
                             ("Once", "Onceway"), ("Lily", "Ilylay"), ("a", "away"), ("TV", "TVAY"), ("the", "ethay")):
            self.assertEqual(dialect.pig_word(english), pig)
            self.assertIn(english.lower(), dialect.english_candidates(pig))

    def test_text_keeps_everything_that_is_not_a_letter(self):
        text = 'Tom said, "Stop!"' + END + "\nHe didn't."
        self.assertEqual(dialect.pig_latin(text), 'Omtay aidsay, "Opstay!"' + END + "\nEhay idnday'tay.")
        self.assertEqual(dialect.shout(text), 'TOM SAID, "STOP!"' + END + "\nHE DIDN'T.")
        self.assertEqual(dialect.shout(text).count(END), 1)                 # the end-of-story marker is not shouted

    def test_scoring_a_text(self):
        english = "the cat sat on the mat and the dog ran"
        words = dialect.vocabulary(english, least=1)
        self.assertEqual(dialect.share_pig_latin(dialect.pig_latin(english), words), 1.0)
        self.assertEqual(dialect.share_pig_latin(english, words), 0.0)
        self.assertEqual(dialect.share_pig_latin("ethay xyzzyay", words), 0.5)          # "xyzzy" is not a known word
        self.assertEqual(dialect.english_candidates("play"), ["pl"])                    # ends in "ay" but is English: no known word
        self.assertEqual(dialect.share_shouted("ABC def"), 0.5)
        self.assertEqual(dialect.vocabulary("a a a b b c", least=2), {"a", "b"})


class Data(unittest.TestCase):
    def test_tokenizer_round_trip(self):
        text = "Once upon a time, caf\u00e9 \u65e5\u672c!" + END + " The end."
        tokenizer = Tokenizer.train("Once upon a time there was a time. " * 20, 300)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.encode(text).count(tokenizer.end), 1)

    def test_chunks_and_skipping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "stories.txt"
            path.write_text("".join(f"story {i} is here.{END}\n" for i in range(40)))
            whole = "".join(data.chunks(path, 10 ** 9, size=100))
            self.assertEqual(whole.count(END), 40)
            later = "".join(data.chunks(path, 10 ** 9, size=100, skip=305))
            self.assertTrue(whole.endswith(later))
            self.assertTrue(later.lstrip().startswith("story"))                         # the story the skip landed in is dropped
            self.assertLess(later.count(END), 40)
            self.assertEqual("".join(data.chunks(path, 250, size=100)).count(END), 8)   # a limit ends at a story boundary

    def test_batches_and_fixed_losses(self):
        tokens = (np.arange(4000) % 37).astype(np.uint16)
        x, y = data.batch(tokens, 5, 24, torch.Generator().manual_seed(0), "cpu")
        self.assertEqual(x.shape, (5, 24))
        torch.testing.assert_close(x[:, 1:], y[:, :-1])
        model = small()
        self.assertEqual(data.loss_on(model, tokens, 3, 24, "cpu"), data.loss_on(model, tokens, 3, 24, "cpu"))
        self.assertFalse(model.training)


class Model(unittest.TestCase):
    def test_the_future_is_hidden(self):
        model, x = small(), torch.randint(0, 40, (2, 16), generator=torch.Generator().manual_seed(0))
        changed = x.clone()
        changed[:, 10:] = (changed[:, 10:] + 1) % 40
        with torch.no_grad():
            torch.testing.assert_close(model(x)[0][:, :10], model(changed)[0][:, :10], atol=1e-5, rtol=1e-5)

    def test_saving(self):
        model = small()
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt", note="x")
            again, stored = load(pathlib.Path(folder) / "m.pt")
        x = torch.randint(0, 40, (2, 12), generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            torch.testing.assert_close(again(x)[0], model(x)[0])
        self.assertEqual(stored["note"], "x")


class Adapters(unittest.TestCase):
    def setUp(self):
        self.x = torch.randint(0, 40, (3, 20), generator=torch.Generator().manual_seed(0))
        self.model = small()
        with torch.no_grad():
            self.before = self.model(self.x)[0]

    def test_a_new_adapter_changes_nothing(self):
        added = adapters.add_lora(self.model, rank=4)
        self.assertEqual(len(added), 2 * 5)                                 # five linear layers in each of two blocks
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.x)[0], self.before)

    def test_counts_and_what_is_trained(self):
        adapters.add_lora(self.model, rank=4)
        per_block = 4 * ((32 + 96) + (32 + 32) + 2 * (32 + 48) + (48 + 32))  # rank * (in + out) for qkv, out, gate, up, down
        self.assertEqual(adapters.trainable(self.model), 2 * per_block)
        names = {name for name, p in self.model.named_parameters() if p.requires_grad}
        self.assertTrue(all(name.endswith((".A", ".B")) for name in names))
        only_attention = small()
        adapters.add_lora(only_attention, rank=4, targets=adapters.ATTENTION)
        self.assertEqual(adapters.trainable(only_attention), 2 * 4 * ((32 + 96) + (32 + 32)))

    def test_a_training_step_moves_only_the_adapters(self):
        adapters.add_lora(self.model, rank=4)
        frozen = {name: p.detach().clone() for name, p in self.model.named_parameters() if not p.requires_grad}
        tokens = (torch.arange(3000) % 40).numpy().astype(np.uint16)
        finetune.fit(self.model, tokens, steps=3, batch=4, lr=1e-2, device="cpu", generator=torch.Generator().manual_seed(0))
        for name, p in self.model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        self.assertTrue(any(module.B.abs().sum() > 0 for module in adapters.adapters(self.model).values()))

    def test_the_update_has_the_rank_and_scale_asked_for(self):
        adapters.add_lora(self.model, rank=3, alpha=12)
        randomise(self.model)
        module = self.model.blocks[0].attention.qkv
        self.assertEqual(module.scale, 4.0)
        self.assertEqual(int(torch.linalg.matrix_rank(module.delta())), 3)
        torch.testing.assert_close(module.delta(), 4.0 * module.B @ module.A)

    def test_merging_gives_the_same_outputs_and_can_be_undone(self):
        adapters.add_lora(self.model, rank=4)
        randomise(self.model)
        with torch.no_grad():
            apart = self.model(self.x)[0]
            self.assertGreater((apart - self.before).abs().max().item(), 1e-3)          # the adapters do something
            adapters.merge(self.model)
            adapters.merge(self.model)                                                  # merging twice adds it once
            torch.testing.assert_close(self.model(self.x)[0], apart, atol=1e-5, rtol=1e-5)
            adapters.unmerge(self.model)
            torch.testing.assert_close(self.model(self.x)[0], apart, atol=1e-5, rtol=1e-5)

    def test_removing(self):
        weights = {name: p.detach().clone() for name, p in self.model.named_parameters()}
        adapters.add_lora(self.model, rank=4)
        randomise(self.model)
        with torch.no_grad():
            apart = self.model(self.x)[0]
        kept = adapters.remove_lora(small(), keep=True)                                  # nothing to remove: a plain model
        self.assertEqual(adapters.adapters(kept), {})
        adapters.remove_lora(self.model, keep=True)
        self.assertEqual(adapters.adapters(self.model), {})
        self.assertEqual(set(dict(self.model.named_parameters())), set(weights))        # the plain model's shape again
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.x)[0], apart, atol=1e-5, rtol=1e-5)
        other = small()
        adapters.add_lora(other, rank=4)
        randomise(other)
        adapters.remove_lora(other, keep=False)
        with torch.no_grad():
            torch.testing.assert_close(other(self.x)[0], self.before, atol=1e-5, rtol=1e-5)

    def test_an_adapter_file_holds_only_the_adapter(self):
        adapters.add_lora(self.model, rank=4)
        randomise(self.model)
        state = adapters.adapter_state(self.model)
        self.assertEqual(sum(v.numel() for v in state.values()), adapters.trainable(self.model))
        fresh = small()
        adapters.add_lora(fresh, rank=4)
        adapters.load_adapter_state(fresh, state)
        with torch.no_grad():
            torch.testing.assert_close(fresh(self.x)[0], self.model(self.x)[0])

    def test_two_adapters_cannot_share_a_layer(self):
        adapters.add_lora(self.model, rank=2)
        with self.assertRaises(ValueError):
            adapters.add_lora(self.model, rank=2)

    def test_the_other_methods_choose_what_they_say(self):
        total = sum(p.numel() for p in self.model.parameters())
        self.assertEqual(adapters.select(self.model, "full"), total)
        self.assertEqual(adapters.select(self.model, "norms"), 5 * 32)                  # two per block and the last one
        self.assertEqual(adapters.select(self.model, "embeddings"), 40 * 32)
        block = sum(p.numel() for p in self.model.blocks[0].parameters())
        self.assertEqual(adapters.select(self.model, "top", top=1), block + 32)
        with self.assertRaises(ValueError):
            adapters.select(self.model, "half")

    def test_singular_values_of_a_known_change(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        after = {k: v.clone() for k, v in before.items()}
        u, v = torch.randn(96, 1, generator=torch.Generator().manual_seed(0)), torch.randn(1, 32, generator=torch.Generator().manual_seed(1))
        after["blocks.0.attention.qkv.weight"] = before["blocks.0.attention.qkv.weight"] + u @ v          # a rank-one change
        values = adapters.singular_values(before, after)
        self.assertEqual(len(values), 10)
        found = values["blocks.0.attention.qkv.weight"]
        self.assertAlmostEqual(found[0].item(), (u.norm() * v.norm()).item(), places=3)
        self.assertLess(found[1].item(), 1e-4)
        self.assertLess(values["blocks.1.ffn.down.weight"].max().item(), 1e-6)


class FineTuning(unittest.TestCase):
    def test_every_run_can_be_set_up(self):
        for name, settings in finetune.RUNS.items():
            model = small()
            settings = {k: v for k, v in settings.items() if k not in ("dialect", "share", "lr")}
            chosen = finetune.prepare_model(model, **settings)
            self.assertTrue(0 < chosen <= sum(p.numel() for p in model.parameters() if p.requires_grad), name)
        self.assertTrue(set(finetune.SAVED) <= set(finetune.RUNS))

    def test_a_low_rank_adapter_learns_a_new_pattern(self):
        """A model that knows one repeating order of seven tokens is taught another order through rank-4 adapters
        alone. (It ends near 0.02 where the limit is about 0.7, on every seed and thread count tried.)"""
        old = (torch.arange(6000) % 7).numpy().astype(np.uint16)
        new = ((torch.arange(6000) * 3) % 7).numpy().astype(np.uint16)
        torch.manual_seed(0)
        model = GPT(SMALL)
        finetune.fit(model, old, steps=150, batch=8, lr=3e-3, device="cpu", generator=torch.Generator().manual_seed(0))
        base_on_new = data.loss_on(model, new, 2, 24, "cpu")
        self.assertGreater(base_on_new, 3.0)                                            # the old order is confidently wrong here
        adapters.add_lora(model, rank=4)
        finetune.fit(model, new, steps=200, batch=8, lr=1e-2, device="cpu", generator=torch.Generator().manual_seed(1))
        self.assertLess(data.loss_on(model, new, 2, 24, "cpu"), 0.1 * base_on_new)
        adapters.remove_lora(model, keep=False)                                         # without the adapter, the old model
        self.assertAlmostEqual(data.loss_on(model, new, 2, 24, "cpu"), base_on_new, places=4)

    def test_generated_stories_and_their_score(self):
        tokenizer = Tokenizer.train("the cat sat on the mat. " * 30, 280)
        torch.manual_seed(0)
        model = GPT(Config(vocab=tokenizer.size, width=32, layers=1, heads=4, context=24, hidden=48)).eval()
        texts = finetune.samples(model, tokenizer, count=3, length=10, device="cpu")
        self.assertEqual(len(texts), 3)
        self.assertEqual(texts, finetune.samples(model, tokenizer, count=3, length=10, device="cpu"))     # same seed, same stories
        self.assertEqual(finetune.follows(["ethay atcay"], "piglatin", {"the", "cat"}), 1.0)
        self.assertEqual(finetune.follows(["THE cat"], "shout", set()), 0.5)

    def test_the_schedule(self):
        self.assertAlmostEqual(finetune.learning_rate(0, 800, 1.0), 1 / 50)
        self.assertAlmostEqual(finetune.learning_rate(49, 800, 1.0), 1.0)
        self.assertAlmostEqual(finetune.learning_rate(799, 800, 1.0), 0.1, places=3)


if __name__ == "__main__":
    unittest.main()
