"""Unit tests runnable before building the native SDK."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock

source = Path(__file__).resolve().parents[1] / "python/local_intelligence_sdk/decisions.py"
spec = importlib.util.spec_from_file_location("decisions", source)
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class DecisionTest(unittest.TestCase):
    def test_stable_ranking(self):
        result = api.rank({"x": -1000, "y": 1000, "z": 999}, min_margin=1)
        self.assertEqual(result.selected, "y")
        self.assertEqual([r.name for r in result.ranking], ["y", "z", "x"])
        self.assertAlmostEqual(sum(r.weight for r in result.ranking), 1)

    def test_abstain(self):
        self.assertIsNone(api.rank({"x": 0, "y": 0}).selected)
        self.assertIsNone(api.rank({"x": 2, "y": 1}, min_margin=2).selected)

    def test_invalid(self):
        for value in (float("nan"), float("inf"), True, "1"):
            with self.assertRaises(ValueError):
                api.rank({"x": value, "y": 1})
        for scores in ({"x": 2}, {" ": 1, "y": 2}, {str(i): i for i in range(27)}):
            with self.assertRaises(ValueError):
                api.rank(scores)

    def test_decide(self):
        scorer = Mock(return_value={"B": 4, "A": 1})
        result = api.decide("Route", {"x": "wait", "y": "run"}, {"note": "abc"},
                            scorer=scorer, min_margin=3)
        self.assertEqual(result.selected, "y")
        scorer.assert_called_once()
        prompt, labels = scorer.call_args.args
        self.assertEqual(labels, ("A", "B"))
        self.assertIn("B = run", prompt)
        self.assertIn('"note": "abc"', prompt)

    def test_wrong_labels(self):
        with self.assertRaises(ValueError):
            api.decide("Route", {"x": "wait", "y": "run"}, {},
                       scorer=lambda *_: {"A": 1, "C": 2})

    def test_validate_before_inference(self):
        scorer = Mock()
        with self.assertRaises(ValueError):
            api.decide("Route", {"x": "wait", "y": "run"}, {}, scorer=scorer, min_margin=-1)
        scorer.assert_not_called()

    def test_mlx_prefetch(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [[2], [4]]

        def generate(*args, logits_processors, **kwargs):
            for a, b in [(3, 7), (8, 2)]:
                logits_processors[0](None, {(0, 2): Mock(item=lambda a=a: a),
                                            (0, 4): Mock(item=lambda b=b: b)})

        score = api.mlx_vlm_scorer(None, Mock(tokenizer=tokenizer), generate=generate)
        self.assertEqual(score("test", ("A", "B")), {"A": 3, "B": 7})

    def test_mlx_token_validation(self):
        for tokens in ([[1], [1]], [[1, 2], [3]]):
            tokenizer = Mock()
            tokenizer.encode.side_effect = tokens
            score = api.mlx_vlm_scorer(None, Mock(tokenizer=tokenizer), generate=Mock())
            with self.assertRaises(ValueError):
                score("test", ("A", "B"))


if __name__ == "__main__":
    unittest.main()
