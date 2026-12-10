"""Find checked methods for school topics outside the training-set patterns."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from app.lessons import Guide


def _cues(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


_CUES = {
    "math": {
        "percent_change": _cues(r"%|процент|пайыз", r"сниз|увелич|скид|подорож|баға|арзанд|қымбат"),
        "fraction_arithmetic": _cues(r"\d+\s*/\s*\d+.*[+\-−].*\d+\s*/\s*\d+", r"бөлшек|дроб|слож|выч|қос|азайт"),
        "rectangle_perimeter": _cues(r"периметр", r"прямоуголь|тік\s*төртбұрыш"),
        "count_two_types": _cues(r"всего|барлығы|барлық|вместе|бірге",
                                   r"машин|велосипед|авто|транспорт|аяқ|ног|билет",
                                   r"кол[её]с|дөңгелек|ног|аяқ|билет"),
        "quadratic": _cues(r"x\s*(?:²|\^\s*2|\*\*\s*2)|х\s*(?:²|\^\s*2)", r"=",
                            r"\A(?![\s\S]*(?:производн|дифференц|туынды|интеграл|[xх]\s*(?:³|\^\s*[3-9])))"),
        "part_percent": _cues(r"%|процент|пайыз", r"дол[яю]|част[ьи]|үлес|бөліг|қатыс"),
        "scale_ratio": _cues(r"масштаб|пропорц|қатынас", r"карт|черт[её]ж|сызба|относит|арақашық|расстоян"),
    },
    "physics": {
        "average_speed": _cues(r"средн\w*.{0,12}скорост|орташа жылдам"),
        "electric_power": _cues(r"мощност|қуат", r"ток|ампер|кедер|напряжен|кернеу|сопротивл|\bом\b"),
        "heat_capacity": _cues(r"тепло[её]мк|жылусыйым|жылу сыйым", r"нагре|охлад|қыза|суыт|температур"),
        "pressure_depth": _cues(r"давлен|қысым", r"глубин|тереңді"),
        "newton_force": _cues(r"ускорен|үдеу", r"сил[ауые]|күш", r"масс|\bкг\b"),
        "density": _cues(r"плотност|тығызды", r"объ[её]м|көлем|масс"),
    },
    "chemistry": {
        "oxidation": _cues(r"степен\w*.{0,8}окислен|тотығу дәреж"),
        "dilution_mass": _cues(r"раствор|ерітінді", r"массов\w*\s+дол|массалық үлес|%|пайыз",
                                r"(?:добав\w*|долил\w*|разбав\w*).{0,45}вод[уыой]|су\s+қос|сумен\s+сұйыл"),
        "reaction_yield": _cues(r"выход\w*.{0,18}(?:реакц|продукт)|шығым",
                                r"теоретическ|теориялық|практическ|практикада"),
        "neutralization": _cues(r"нейтрализ|бейтарап", r"кислот|қышқыл|hcl|h₂so₄", r"моль|naoh|koh"),
        "indicator": _cues(r"фенолфталеин|лакмус|метилоранж", r"цвет|сред[ауые]|ортас|тү[сc]"),
        "molarity": _cues(r"молярн\w*.{0,12}концентрац|молярлық концентра", r"\bмл\b|литр|\bл\b|көлем"),
    },
    "informatics": {
        "loop_trace": _cues(r"\bfor\s+\w+\s+in\b|\bwhile\b", r"print\s*\(|в конце|шығара|соңын"),
        "python_slice": _cues(r"\[\s*-?\d*\s*:\s*-?\d*(?:\s*:\s*-?\d+)?\s*\]", r"python|print|тізім|строк"),
        "list_trace": _cues(r"\b\w+\[\s*-?\d+\s*\]", r"print\s*\(|шығар|вывед"),
        "radix": _cues(r"двоичн|шестнадцатеричн|восьмеричн|екілік|он алтылық|сегіздік",
                       r"перевед|перевест|систем|запиш|ауыстыр|санау жүй|түрінде"),
        "division_remainder": _cues(r"//|%|div\b|mod\b", r"остат|қалдық|бөлінді|целочисл"),
        "logic_eval": _cues(r"логическ|логик|логикалық", r"\band\b|\bor\b|\bnot\b|¬|∨|∧|ақиқат|ложь|истина"),
    },
}


@dataclass(frozen=True)
class Plan:
    label: str
    guide: Guide


class PlanLibrary:
    def __init__(self, path: Path):
        self.plans: dict[tuple[str, str], tuple[Plan, Plan]] = {}
        with path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                self.plans[row["method"], row["language"]] = (
                    Plan(row["setup_label"], Guide(
                        row["diagnosis"], (row["setup"], row["apply"]), row["setup_question"]
                    )),
                    Plan(row["check_label"], Guide(
                        row["diagnosis"], (row["check"], row["apply"]), row["check_question"]
                    )),
                )

    def candidates(self, row: dict) -> tuple[Plan, ...]:
        """Only offer methods whose defining cues all appear in the task."""
        text = row["task"].casefold()
        for method, cues in _CUES.get(row["subject"], {}).items():
            if all(cue.search(text) for cue in cues):
                return self.plans.get((method, row["language"]), ())
        return ()
