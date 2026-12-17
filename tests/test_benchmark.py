import unittest

from attribution.benchmark import TimedCache, metrics


class BenchmarkTests(unittest.TestCase):
    def test_newcomers_compete_against_old_authors(self):
        result = metrics(["old", "new", "new"], [["old"], ["old", "new"], ["new"]], ["new"])
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["macro_f1"], 2/3)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["top3"], 1.0)

    def test_encode_once_per_work(self):
        class Stub:
            version = "fake"
            calls = 0

            def encode(self, text):
                self.calls += 1
                return [self.calls]

        cache = TimedCache(Stub())
        self.assertEqual(cache.encode("one"), [1])
        self.assertEqual(cache.encode("two"), [2])
        self.assertEqual(cache.encode("one"), [1])
        self.assertEqual(cache.encoder.calls, 2)
