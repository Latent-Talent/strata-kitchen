"""CPU tests for verified MTP deltas and Qwen4 template arguments."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from strata_kitchen.comfy import autonomous_benchmark as bench
from strata_kitchen.tokenizer import encode_chat


class Hidden:
    def __getitem__(self, key):
        return self

    def contiguous(self):
        return self


class Model:
    max_batch = max_context = qsa_budget = 128
    mode = "test"
    gdn_mode = "window"
    ple_hash = SimpleNamespace(ngram=2)

    def draft(self, tokens, hidden, state, check):
        state.position += len(tokens)
        # Propose 2 correctly, then a wrong 9 instead of 3.
        return (9 if tokens[-1] == 2 else tokens[-1]+1), Hidden()

    def __call__(self, window, state, check, all_logits):
        return [token+1 for token in window], Hidden()


def run(limit, stops, callback):
    def prefill(model, ids, state, check, chunk):
        state.position = len(ids)
        return 1, Hidden()

    def commit(state, saved, window, keep, *args, **kwargs):
        state.position += keep

    with patch.multiple(bench, sync=lambda model: None, prefill_sequence=prefill,
                        pick=lambda x: x, logits_ids=lambda x: x,
                        begin_trace=lambda state: None, commit_prefix=commit,
                        fork_state=lambda state, **kw: SimpleNamespace(position=state.position),
                        torch=SimpleNamespace(cat=lambda *args: Hidden())):
        return bench.generate_window(Model(), [10, 11], stops, limit, lambda: None,
                                     depth=4, on_tokens=callback)


class VerifiedStream(unittest.TestCase):
    def test_limits_rejection_and_eos(self):
        for limit, stops, expected in [(1, set(), [1]), (6, {1}, []),
                                       (6, {2}, [1]), (6, {3}, [1, 2]),
                                       (6, set(), [1, 2, 3, 4, 5, 6])]:
            with self.subTest(limit=limit, stops=stops):
                chunks = []
                result = run(limit, stops, chunks.append)
                self.assertTrue(all(isinstance(c, tuple) and c for c in chunks))
                self.assertEqual([i for c in chunks for i in c], expected)
                self.assertEqual(result["generated_ids"], expected)
                self.assertEqual(run(limit, stops, None)["generated_ids"], expected)

    def test_abort(self):
        def cancel(ids):
            if 2 in ids:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            run(6, set(), cancel)

    def test_template(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        for thinking, effort in [(False, "off"), (True, "high")]:
            encode_chat(tokenizer, "question", thinking=thinking, system_prompt="system")
            tokenizer.apply_chat_template.assert_called_with(
                [{"role": "system", "content": "system"}, {"role": "user", "content": "question"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
                reasoning_effort=effort)
