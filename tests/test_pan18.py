import json
import unittest
from io import BytesIO
from zipfile import ZipFile

from attribution.pan18 import load_problems


def bundle(overlap=False, missing_test=False):
    root = "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20"
    authors = ["candidate1", "candidate2"]
    info = {"unknown-folder": "unknown",
            "candidate-authors": [{"author-name": a} for a in authors]}
    collection = [{"problem-name": f"problem{i}", "language": "en"} for i in range(4)]
    inner = BytesIO()
    with ZipFile(inner, "w") as archive:
        archive.writestr(root + "/collection-info.json", json.dumps(
            collection + [{"problem-name": "other", "language": "fr"}]))
        for problem in collection:
            folder = root + "/" + problem["problem-name"] + "/"
            archive.writestr(folder + "problem-info.json", json.dumps(info))
            for author in authors:
                for i in range(6):
                    archive.writestr(f"{folder}{author}/known{i}.txt",
                                     f"Reference {author} {i % 5}")
            truth = []
            for i, author in enumerate(authors + authors[:1]):
                path = f"unknown{i}.txt"
                truth.append({"true-author": author, "unknown-text": path})
                text = f"Reference  {author} 0" if overlap else f"Test {author}"
                if not missing_test or i > 0:
                    archive.writestr(folder + "unknown/" + path, text)
            archive.writestr(folder + "ground-truth.json", json.dumps({"ground_truth": truth}))
    outer = BytesIO()
    with ZipFile(outer, "w") as archive:
        archive.writestr("training.zip", b"ignored")
        archive.writestr(root + ".zip", inner.getvalue())
    return outer


class Pan18Test(unittest.TestCase):
    def test_seeded_references_and_fixed_official_tests(self):
        problems = load_problems(bundle())
        self.assertEqual(len(problems), 4)
        self.assertEqual(problems, load_problems(bundle(), seed=42))
        other_seed = load_problems(bundle(), seed=7)
        self.assertNotEqual(problems[0].references, other_seed[0].references)
        for problem, other in zip(problems, other_seed):
            self.assertEqual(len(problem.newcomers), 1)
            self.assertIn(problem.newcomers[0], problem.references)
            self.assertEqual(len(problem.tests), 3)
            self.assertEqual(problem.tests, other.tests)
            self.assertEqual(problem.tests[0], problem.tests[2])
            self.assertEqual(len(problem.manifest["duplicates"]), 3)
            self.assertNotIn("Reference ", json.dumps(problem.manifest))
            for author, texts in problem.references.items():
                self.assertEqual(len(set(texts)), 5)
                paths = problem.manifest["references"][author]
                expected = {f"{author}/known{i}.txt": f"Reference {author} {i}"
                            for i in range(5)}
                self.assertEqual(texts, [expected[path] for path in paths])

    def test_rejects_normalized_reference_test_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load_problems(bundle(overlap=True))

    def test_rejects_missing_official_test(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            load_problems(bundle(missing_test=True))
