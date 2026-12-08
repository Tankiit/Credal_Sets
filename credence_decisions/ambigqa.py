"""Load AmbigNQ questions and export original/clarified pairs for QA experiments."""

import argparse
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


LIGHT_ARCHIVE = "https://nlp.cs.washington.edu/ambigqa/data/ambignq_light.zip"
SPLIT_FILES = {
    "train": ("train_light.json", "train.json"),
    "validation": ("dev_light.json", "dev.json", "validation.json"),
}


@dataclass(frozen=True)
class Interpretation:
    question: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Annotation:
    kind: str
    interpretations: tuple[Interpretation, ...]


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    question: str
    annotations: tuple[Annotation, ...]

    @property
    def has_multiple_interpretations(self) -> bool:
        return any(annotation.kind == "multipleQAs" for annotation in self.annotations)


@dataclass(frozen=True)
class ClarificationPair:
    id: str
    group: str
    split: str
    original: str
    clarified: str
    aliases: tuple[str, ...]
    annotation_index: int
    interpretation_index: int


def _pairs(record):
    """Expand native row-oriented or Hugging Face column-oriented QA pairs."""
    if isinstance(record, dict):
        return zip(record["question"], record["answer"], strict=True)
    return ((pair["question"], pair["answer"]) for pair in record)


def _annotations(record):
    if isinstance(record, dict):
        for kind, answers, pairs in zip(
            record["type"], record["answer"], record["qaPairs"], strict=True
        ):
            yield {"type": kind, "answer": answers, "qaPairs": pairs}
    else:
        yield from record


def _interpretation(question, aliases):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a nonempty question")
    if not isinstance(aliases, list) or not aliases or any(
        not isinstance(alias, str) or not alias.strip() for alias in aliases
    ):
        raise ValueError("Expected a nonempty list of answer aliases")
    return Interpretation(question, tuple(aliases))


def parse_question(row, split: str) -> Question:
    """Preserve each reference annotation, interpretation and alias in source order."""
    source_id = row["id"]
    if not isinstance(source_id, (str, int)) or not str(source_id).strip():
        raise ValueError("Expected a nonempty question ID")
    question = row["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Expected a nonempty original question")
    annotations = []
    for annotation in _annotations(row["annotations"]):
        kind = annotation["type"]
        if kind == "singleAnswer":
            interpretations = (_interpretation(question, annotation["answer"]),)
        elif kind == "multipleQAs":
            interpretations = tuple(
                _interpretation(rewrite, aliases) for rewrite, aliases in _pairs(annotation["qaPairs"])
            )
            if len(interpretations) < 2:
                raise ValueError("A multipleQAs annotation needs at least two interpretations")
        else:
            raise ValueError(f"Unknown annotation type {kind!r}")
        annotations.append(Annotation(kind, interpretations))
    if not annotations:
        raise ValueError("Expected at least one reference annotation")
    return Question(str(source_id), split, question, tuple(annotations))


def _read_archive(archive, filenames):
    for filename in filenames:
        members = [name for name in archive.namelist() if Path(name).name == filename]
        if len(members) > 1:
            raise ValueError(f"Archive contains multiple copies of {filename}")
        if members:
            with archive.open(members[0]) as file:
                return json.load(file)
    raise ValueError(f"Archive does not contain any of {', '.join(filenames)}")


def _read_rows(split, source):
    filenames = SPLIT_FILES[split]
    if source is None:
        with urlopen(LIGHT_ARCHIVE, timeout=30) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                return _read_archive(archive, filenames)
    if source.is_dir():
        directory = source
        source = next((directory / name for name in filenames if (directory / name).is_file()), None)
        if source is None:
            raise ValueError(f"{directory} does not contain any of {', '.join(filenames)}")
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            return _read_archive(archive, filenames)
    with source.open(encoding="utf-8") as file:
        return json.load(file)


def load_questions(split: str, source: Path | None = None, limit: int | None = None):
    """Yield the official train or validation questions from local or published data."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown AmbigNQ split {split!r}")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    rows = _read_rows(split, source)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of AmbigNQ questions")
    seen = set()
    for row in islice(rows, limit):
        try:
            item = parse_question(row, split)
        except (ValueError, KeyError, TypeError) as error:
            source_id = row.get("id") if isinstance(row, dict) else None
            raise ValueError(f"Invalid AmbigNQ {split} record {source_id!r}: {error}") from error
        if item.id in seen:
            raise ValueError(f"Duplicate AmbigNQ question ID {item.id!r}")
        seen.add(item.id)
        yield item


def clarification_pairs(questions):
    """Yield each annotated rewrite with only its own answer aliases."""
    for question in questions:
        for index, annotation in enumerate(question.annotations):
            if annotation.kind != "multipleQAs":
                continue
            for branch, interpretation in enumerate(annotation.interpretations):
                yield ClarificationPair(
                    f"{question.id}:{index}:{branch}", question.id, question.split,
                    question.question, interpretation.question, interpretation.aliases, index, branch,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_FILES, required=True)
    parser.add_argument("--source", type=Path, help="Local ZIP, extracted directory, or split JSON")
    parser.add_argument("--view", choices=("questions", "pairs"), default="pairs")
    parser.add_argument("--limit", type=int, help="Limit original questions before expanding pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        questions = load_questions(args.split, args.source, args.limit)
        records = clarification_pairs(questions) if args.view == "pairs" else questions
        lines = [json.dumps(asdict(record), ensure_ascii=False) for record in records]
        with args.output.open("x", encoding="utf-8") as output:
            output.writelines(line + "\n" for line in lines)
        print(f"Wrote {len(lines)} AmbigNQ {args.view} to {args.output}")
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
