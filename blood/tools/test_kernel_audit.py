"""Offline regression checks for the published Qwen comparisons, using only the standard library."""

import csv
import json
import shutil
import unittest
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import qwen_chat
import qwen_text
from kernel_contexts import ARCHIVE, graph_reference, read_contexts
from kernel_replay import DEVICES, ENGINES, MODELS, REFS, prefix, read_runs
from kernel_scores import read_audit

CSV = Path(__file__).with_name("kernel-0.6.csv")
SINGLE = CSV.with_name("kernel-0.6-single.csv")


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class ArchiveTests(unittest.TestCase):
    def test_reference_continuations(self):
        old = read_runs(CSV.with_name("kernel-0.5.csv"), require_full=True)
        differences = {
            case: prefix(ref, previous) + 1
            for case, (_, ref, _, previous) in old.items()
            if ref != previous
        }
        self.assertEqual(differences, {
            (MODELS["q3"], "cuda", "dialog"): 27,
            (MODELS["q35"], "cuda", "dialog"): 31,
            (MODELS["q25"], "cuda", "dialog"): 106,
            (MODELS["q25"], "vulkan", "long"): 43,
        })
        for path, batch in ((CSV, "4"), (SINGLE, "1")):
            rates = {}
            runs = read_runs(path, require_speed=True, require_full=True, medians=rates)
            rows = read_csv(path)
            self.assertEqual({row["batch"] for row in rows}, {"", batch})
            for case, (ids, original, previous, current) in runs.items():
                self.assertEqual((ids, original), old[case][:2])
                self.assertEqual(previous, old[case][3])
                self.assertEqual(original, current)
                self.assertEqual(tuple(rates[case]), ENGINES)
                for engine in ENGINES:
                    times = [float(r["predicted_ms"]) for r in rows
                             if (r["model"], r["backend"], r["prompt"], r["engine"]) == (*case, engine)]
                    self.assertAlmostEqual(rates[case][engine], median(127000 / t for t in times), delta=.001)

    def test_short_prompt_uses_the_same_device_and_preserves_custom_fixtures(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        contexts = read_contexts(ARCHIVE)
        self.assertEqual(len(contexts), 600)
        self.assertEqual(sum(len(seq) for _, seq in contexts.values()), 22560)
        for model in MODELS.values():
            path = REFS / f"{model}.json"
            original = json.loads(path.read_text())
            self.assertEqual(graph_reference(path, "cpu"), original)
            copy = Path(folder.name) / path.name
            shutil.copyfile(path, copy)
            for device in DEVICES:
                self.assertEqual(graph_reference(copy, device), original)
                ids, seq = contexts[model, device, "france"]
                self.assertEqual(graph_reference(path, device)["full_ids"], ids + seq)


class CorruptionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / "measurements.csv"
        shutil.copyfile(CSV.with_suffix(".tokens.json"), self.csv.with_suffix(".tokens.json"))

    def test_chat_comparison_rejects_missing_duplicate_and_different_results(self):
        args = SimpleNamespace(q3=Path("qwen.gguf"))
        results = [(("special", i, flag), ([i], text))
                   for i, text in enumerate(qwen_chat.SPECIAL) for flag in (False, True)]
        results += [(("template", i, flag), (str(i), [i]))
                    for i in range(len(qwen_chat.HISTORY)) for flag in (None, False, True)]
        results += [((route, i, flag), str(i)) for i, flag in qwen_chat.GENERATE
                    for route in ("chat", "completion")]
        self.assertEqual(len(results), 75)
        changed = list(results)
        changed[-1] = (changed[-1][0], "different token")
        for index in (1, 2):
            for bad, why in ((results[:-1], "incomplete"), (results + results[:1], "duplicate"),
                             (changed, "mismatch")):
                answers = [results] * 3
                answers[index] = bad
                with (
                    self.subTest(index=index, reason=why),
                    patch.object(qwen_chat, "serve", return_value=nullcontext(1234)),
                    patch.object(qwen_chat, "responses", side_effect=answers),
                    self.assertRaisesRegex(ValueError, why),
                ):
                    qwen_chat.compare(args, "q3", "cuda", self.csv.parent)

    def test_raw_text_checks_both_tokenization_and_generation_in_each_mode(self):
        args = SimpleNamespace(q3=Path("qwen.gguf"))
        prompt = qwen_text.PROMPTS[0]
        # The reference runs first, followed by batch 4 and then batch 1.
        for index, batch in enumerate((4, 1), 1):
            for stage in ("input", "generated"):
                with self.subTest(batch=batch, stage=stage):
                    inputs, outputs = [[7, 8]] * 3, [[3, 4]] * 3
                    changed = inputs if stage == "input" else outputs
                    changed[index] = [changed[index][0], 9]
                    with (
                        patch.object(qwen_text, "serve", return_value=nullcontext(1234)),
                        patch.object(qwen_text, "tokenize", side_effect=inputs),
                        patch.object(qwen_text, "complete", side_effect=outputs),
                        self.assertRaisesRegex(ValueError, f"batch-{batch} {stage} ID 2 differs"),
                    ):
                        qwen_text.compare(args, "q3", "cuda", self.csv.parent, [prompt])

    def test_invalid_times_cache_lengths_and_order(self):
        for name, value in (("predicted_ms", "nan"), ("cache_n", "1"), ("prompt_n", "0"),
                            ("order", "3"), ("round", "2"), ("common_prefix", "127")):
            with self.subTest(field=name), self.assertRaises(ValueError):
                rows = read_csv(CSV)
                rows[0][name] = value
                write_csv(self.csv, rows)
                read_runs(self.csv)

    def test_missing_cases_and_slowdowns(self):
        rows = read_csv(CSV)
        write_csv(self.csv, [r for r in rows if r["prompt"] != "long"])
        with self.assertRaisesRegex(ValueError, "incomplete Qwen grid"):
            read_runs(self.csv, require_full=True)
        for row in rows:
            if row["engine"] == ENGINES[-1]:
                row.update(predicted_ms="127000", decode_tps="1")
        write_csv(self.csv, rows)
        with self.assertRaisesRegex(ValueError, "slower"):
            read_runs(self.csv, require_speed=True)

    def test_changed_token(self):
        path = self.csv.with_suffix(".tokens.json")
        data = json.loads(path.read_text())
        next(iter(data.values()))[-1] ^= 1
        path.write_text(json.dumps(data))
        shutil.copyfile(CSV, self.csv)
        with self.assertRaisesRegex(ValueError, "token digest"):
            read_runs(self.csv)

    def test_logit_digests_and_coverage(self):
        cases = {k: (ids, ref) for k, (ids, ref, _, _) in read_runs(CSV).items()}
        weights = {}
        for path, tasks in ((CSV, cases), (ARCHIVE, read_contexts(ARCHIVE))):
            scores = path.with_suffix(".scores.csv")
            audit = read_audit(scores, tasks)
            count = sum(int(r["vocab"]) * int(r["steps"]) for r in audit.values())
            self.assertEqual(count, 424083456 if path == CSV else 4152483840)
            for (model, _, _), row in audit.items():
                self.assertEqual(weights.setdefault(model, row["model_sha256"]), row["model_sha256"])
            rows = read_csv(scores)
            write_csv(self.csv, rows[:-1])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_audit(self.csv, tasks)
            rows[0]["blood_4_sha256"] = "0" * 64
            write_csv(self.csv, rows)
            with self.assertRaisesRegex(ValueError, "score mismatch"):
                read_audit(self.csv, tasks)
        self.assertEqual(weights, {
            MODELS["q25"]: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
            MODELS["q3"]: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
            MODELS["q35"]: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
        })


if __name__ == "__main__":
    unittest.main()
