"""Look up checked teaching methods using task wording from the public training set."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Guide:
    diagnosis: str
    hints: tuple[str, str]
    question: str


_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)?")
_SPACE = re.compile(r"\s+")


def _pattern(task: str) -> str:
    # Keep operators, chemical symbols, and Python indentation. Only vary numbers.
    lines = []
    for line in task.casefold().strip().splitlines():
        body = line.lstrip()
        indentation = line[:len(line) - len(body)]
        lines.append(indentation + _SPACE.sub(" ", _NUMBER.sub("#", body)).rstrip())
    return "\n".join(lines)


def _trigrams(pattern: str) -> set[str]:
    return {pattern[i:i + 3] for i in range(len(pattern) - 2)}


# Short concept checks also cover common classroom questions outside the CSV.
# Each entry requires every listed cue; cues in a group are alternatives.
_CONCEPT_CUES = {
    "math": {
        "площадь круга": (r"площад|аудан", r"круг|дөңгелек", r"радиус|диаметр"),
        "площадь треугольника": (r"площад|аудан", r"треугольник|үшбұрыш", r"основан|табан", r"высот|биікті"),
        "линейное уравнение": (r"уравнен|теңдеу", r"\d*x\s*[+\-−]\s*\d+\s*=\s*[+\-−]?\d+\b"),
    },
    "physics": {
        "кинетическая энергия": (r"кинетическ|кинетикалық", r"энерги|энергия", r"масс|\bкг\b", r"скорост|жылдамдық|м/с"),
        "плавание тел": (r"плавает|всплывает|тонет|қалқи|қалқу|бата|қалқып", r"вод[аыуе]|жидкост|\bсу(?:да|дың|ға)?\b|сұйық"),
        "закон Ома": (r"закон ома|ом заңы|ом заңын|\bом\b", r"напряжен|кернеу", r"ток|current"),
    },
    "chemistry": {
        "расчёт по недостатку": (
            r"→|->", r"взяли|алынды", r"образу|түзі",
            r"\d+\s*(?:г|кг)\b.{0,60}\d+\s*(?:г|кг)\b",
        ),
        "баланс реакции": (r"уравняй|уравняйте|расставь.{0,20}коэффициент|теңестір|коэффициенттерді қой", r"→|->"),
        "проводимость растворов": (r"раствор|ерітінді", r"проводит|проводимость|өткіз", r"электр|ток"),
    },
    "informatics": {
        "отсутствующий ключ": (r"\bkeyerror\b|отсутствующ.{0,20}ключ|жоқ.{0,20}кілт", r"словар|сөздік|\bdict\b"),
        "индексация списка": (r"список|списка|массив|тізім", r"индекс", r"последн|соңғы", r"длин|ұзынды"),
    },
}
CONCEPTS = {
    subject: {
        topic: tuple(re.compile(cue) for cue in cues) for topic, cues in topics.items()
    }
    for subject, topics in _CONCEPT_CUES.items()
}


@dataclass(frozen=True)
class Example:
    topic: str
    trigrams: set[str]
    row: dict[str, str]


class LessonIndex:
    def __init__(self, train_path: Path, guides_path: Path):
        self.guides: dict[tuple[str, str], Guide] = {}
        with guides_path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                self.guides[row["topic"], row["language"]] = Guide(
                    row["diagnosis"], (row["first_hint"], row["next_hint"]), row["check_question"]
                )
        self.patterns: dict[tuple[str, str], dict[str, Example]] = defaultdict(dict)
        with train_path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if row.get("is_correct") != "false" or not row.get("ref_hints"):
                    continue
                key = row["subject"], row["language"]
                pattern = _pattern(row["task"])
                self.patterns[key].setdefault(pattern, Example(row["topic"], _trigrams(pattern), row))

    def match(self, row: dict) -> tuple[Guide | None, dict | None]:
        """Return a method only for a confident match, and a relevant example for Qwen."""
        key = row["subject"], row["language"]
        examples = self.patterns.get(key, {})
        pattern = _pattern(row["task"])
        exact = examples.get(pattern)
        if exact is not None:
            return self._guide(row, exact), exact.row

        trigrams = _trigrams(pattern)
        best_by_topic: dict[str, tuple[float, Example]] = {}
        for example in examples.values():
            shared = len(trigrams & example.trigrams)
            if not shared:
                continue
            score = 2 * shared / (len(trigrams) + len(example.trigrams))
            current = best_by_topic.get(example.topic)
            if current is None or score > current[0]:
                best_by_topic[example.topic] = (score, example)
        ranked = sorted(best_by_topic.values(), key=lambda match: match[0], reverse=True)
        if not ranked:
            return self._concept(row), None
        score, example = ranked[0]
        second = ranked[1][0] if len(ranked) > 1 else 0
        # A high score and a clear lead avoid applying the wrong formula to a new task.
        # Use approximate matches to explain prose, never to select a method for code.
        guide = None
        if "\n" not in pattern and score >= 0.82 and score - second >= 0.15:
            guide = self._guide(row, example)
        return guide or self._concept(row), example.row if score >= 0.48 else None

    def _concept(self, row: dict) -> Guide | None:
        task = row["task"].casefold()
        for topic, cues in CONCEPTS.get(row["subject"], {}).items():
            if all(cue.search(task) for cue in cues):
                # A sector or annulus is not a whole circle. The equations here are first-degree.
                if topic == "площадь круга" and re.search(r"сектор|кольц|сегмент|жарты", task):
                    continue
                if topic == "линейное уравнение" and re.search(r"x\s*(?:\^|²|³)|\d\s*/\s*x", task):
                    continue
                return self.guides.get((topic, row["language"]))
        return None

    def _guide(self, row: dict, example: Example) -> Guide | None:
        if example.topic == "логарифмическое неравенство с основанием меньше 1":
            # Number masking must not confuse an increasing logarithm with a decreasing one.
            basis = re.search(r"log\s*_?[₀0]\s*[,.]\s*[0-9₀-₉]+", row["task"].casefold())
            if basis is None:
                return None
        return self.guides.get((example.topic, row["language"]))
