"""Tests for AmbigNQ normalization and group-preserving clarification pairs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from .ambigqa import clarification_pairs, load_questions, parse_question


SINGLE = {"type": "singleAnswer", "answer": ["City Hall", "The City Hall"]}
MULTIPLE = {
    "type": "multipleQAs",
    "qaPairs": [
        {"question": "Where did the first meeting take place?", "answer": ["City Hall"]},
        {"question": "Where did the second meeting take place?", "answer": ["Town Library", "Library"]},
    ],
}
ROW = {"id": "sample", "question": "Where did the meeting take place?",
       "annotations": [SINGLE, MULTIPLE]}


class AmbigQATests(unittest.TestCase):
    def test_pairs_keep_group_and_branch_specific_aliases(self):
        question = parse_question(ROW, "train")
        self.assertTrue(question.has_multiple_interpretations)
        self.assertEqual(len(question.annotations), 2)
        first, second = clarification_pairs([question])
        self.assertEqual((first.group, second.group), ("sample", "sample"))
        self.assertEqual(first.original, ROW["question"])
        self.assertEqual(second.clarified, MULTIPLE["qaPairs"][1]["question"])
        self.assertEqual((first.id, second.id), ("sample:1:0", "sample:1:1"))
        self.assertEqual((first.aliases, second.aliases), (("City Hall",), ("Town Library", "Library")))

    def test_hugging_face_layout_matches_native_layout(self):
        hf_layout = {
            "type": ["singleAnswer", "multipleQAs"],
            "answer": [SINGLE["answer"], []],
            "qaPairs": [
                {"question": [], "answer": []},
                {"question": [branch["question"] for branch in MULTIPLE["qaPairs"]],
                 "answer": [branch["answer"] for branch in MULTIPLE["qaPairs"]]},
            ],
        }
        self.assertEqual(parse_question({**ROW, "annotations": hf_layout}, "train"),
                         parse_question(ROW, "train"))

    def test_archive_uses_official_split_filenames(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "dataset.zip"
            with ZipFile(archive, "w") as file:
                file.writestr("data/train_light.json", json.dumps([ROW]))
                file.writestr("data/dev_light.json", json.dumps([{**ROW, "id": "dev"}]))
            train, = load_questions("train", archive)
            validation, = load_questions("validation", archive)
            self.assertEqual((train.id, validation.id), ("sample", "dev"))
            self.assertEqual((train.split, validation.split), ("train", "validation"))

    def test_duplicate_source_ids_fail_clearly(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "train.json"
            source.write_text(json.dumps([ROW, ROW]), encoding="utf-8")
            self.assertEqual(len(list(load_questions("train", source, limit=1))), 1)
            with self.assertRaisesRegex(ValueError, "Duplicate.*sample"):
                list(load_questions("train", source))


if __name__ == "__main__":
    unittest.main()
