"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer, normalize
from app.lessons import Guide, LessonIndex
from app.plans import Plan, PlanLibrary

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
LANGUAGE_NAMES = {"ru": "русский (ru)", "kk": "қазақ тілі (kk)"}
KAZAKH_LETTERS = frozenset("әғқңөұүһі")
NUMBER_TOKEN = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?(?!\w)")
UNEXPECTED_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 1},
        "hint_steps": {
            "type": "array", "minItems": 2, "maxItems": 4,
            "items": {"type": "string", "minLength": 1},
        },
        "check_question": {"type": "string", "minLength": 1},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    language = LANGUAGE_NAMES.get(row["language"], row["language"])
    message = (
        f"Язык ответа: {language}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nПопытка ученика: {row['student_answer'] or 'не указана'}"
    )
    if row["correct_answer"]:
        result = "верен" if is_same_answer(row["student_answer"], row["correct_answer"]) else "неверен"
        message += f"\nРезультат проверки попытки: {result}."
    return message + " Не повторяй результат вычислений."


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split(" | ") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    diagnosis = data.get("diagnosis")
    hints = data.get("hint_steps")
    question = data.get("check_question")
    if not isinstance(diagnosis, str) or not isinstance(question, str) or not isinstance(hints, list):
        return None
    if not all(isinstance(hint, str) for hint in hints):
        return None
    return TutorAnswer(diagnosis.strip(), [hint.strip() for hint in hints if hint.strip()], question.strip())


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Страховка: выкидываем подсказки, где модель всё-таки назвала ответ."""
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer(h, correct, task)]
    diagnosis = ans.diagnosis if not leaks_answer(ans.diagnosis, correct, task) else ""
    check = ans.check_question if not leaks_answer(ans.check_question, correct, task) else ""
    return TutorAnswer(diagnosis, hints, check)


def guide_answer(guide: Guide, row: dict) -> TutorAnswer:
    diagnosis = guide.diagnosis
    if row["correct_answer"] and is_same_answer(row["student_answer"], row["correct_answer"]):
        confirmation = "Жауабың дұрыс." if row["language"] == "kk" else "Ответ верный."
        diagnosis = f"{confirmation} {diagnosis}"
    return TutorAnswer(diagnosis, list(guide.hints), guide.question)


def is_usable(answer: TutorAnswer, language: str) -> bool:
    if not answer.diagnosis or not 2 <= len(answer.hint_steps) <= 4:
        return False
    if len(set(answer.hint_steps)) != len(answer.hint_steps) or not answer.check_question.endswith("?"):
        return False
    pieces = [answer.diagnosis, *answer.hint_steps, answer.check_question]
    if any(UNEXPECTED_SCRIPT.search(part) for part in pieces):
        return False
    if language == "kk":
        return all(KAZAKH_LETTERS.intersection(part.lower()) for part in pieces)
    return not KAZAKH_LETTERS.intersection(answer.text().lower())


SUBJECT_FALLBACKS = {
    ("math", "ru"): Guide(
        "Проверь переход от условия к выражению, которое нужно вычислить или решить.",
        ("Выпиши искомую величину и ограничения на неё рядом с данными из условия.",
         "Запиши промежуточное выражение и проверь, получится ли из него исходное условие."),
        "Какие значения нужно исключить до дальнейших преобразований?",
    ),
    ("math", "kk"): Guide(
        "Шарттан шешілетін немесе есептелетін өрнекке қалай өткеніңді тексер.",
        ("Ізделетін шаманы және оған қойылатын шектеулерді шарттағы деректердің жанына жаз.",
         "Аралық өрнекті жазып, одан бастапқы шартты қайта алуға болатынын тексер."),
        "Келесі түрлендіруден бұрын қандай мәндерді алып тастау керек?",
    ),
    ("physics", "ru"): Guide(
        "Проверь, что все величины относятся к одному телу или системе и записаны в согласованных единицах.",
        ("Отдельно запиши известные и искомую величины с единицами измерения.",
         "Выбери закон, связывающий эти величины. Проверь размерность искомой величины до подстановки."),
        "В каких единицах должна получиться искомая величина?",
    ),
    ("physics", "kk"): Guide(
        "Шамалардың бір денеге не бір жүйеге қатысты екенін және бірліктері сәйкес екенін тексер.",
        ("Белгілі және ізделетін шамаларды өлшем бірліктерімен бірге бөлек жаз.",
         "Осы шамаларды байланыстыратын заңды таңда. Сандарды қоймас бұрын ізделетін шаманың өлшемін тексер."),
        "Ізделетін шама қай өлшем бірлігімен шығуы керек?",
    ),
    ("chemistry", "ru"): Guide(
        "Проверь, к какому веществу относится каждая величина и в каких единицах она задана.",
        ("Выпиши данные рядом с формулами соответствующих веществ.",
         "Запиши связь между заданными и искомой величинами, сохраняя единицы и коэффициенты реакции, если она дана."),
        "Какая величина связывает данные из условия с тем, что нужно найти?",
    ),
    ("chemistry", "kk"): Guide(
        "Әр шама қай затқа тиесілі екенін және қандай бірлікпен берілгенін тексер.",
        ("Шарттағы деректерді тиісті заттардың формулаларының жанына жаз.",
         "Белгілі және ізделетін шамалардың байланысын жаз. Бірліктерді және реакция берілсе, коэффициенттерді сақта."),
        "Шарттағы деректерді ізделетін нәтижемен қай шама байланыстырады?",
    ),
    ("informatics", "ru"): Guide(
        "Проверь, совпадает ли то, что ты считаешь или отслеживаешь, с тем, что спрашивает задача.",
        ("Возьми небольшой допустимый вход и отдельно выпиши начальное состояние.",
         "Пройди шаги по порядку, отмечая изменения и условие остановки. Затем примени этот способ к заданному входу."),
        "Какой шаг меняет именно ту величину, которую просит найти задача?",
    ),
    ("informatics", "kk"): Guide(
        "Санап не бақылап отырған шамаң тапсырмада сұралған шамамен сәйкес екенін тексер.",
        ("Шартқа сай шағын кіріс мәнін ал да, бастапқы күйді бөлек жаз.",
         "Өзгерістер мен тоқтау шартын белгілеп, қадамдарды кезекпен орында. Кейін осы тәсілді берілген дерекке қолдан."),
        "Қай қадам тапсырмада сұралған шаманы өзгертеді?",
    ),
}


def fallback_answer(row: dict) -> TutorAnswer:
    guide = SUBJECT_FALLBACKS.get((row["subject"], row["language"]))
    if guide is not None:
        fallback = remove_leaks(guide_answer(guide, row), row)
        if is_usable(fallback, row["language"]):
            return fallback
    return remove_leaks(RuleBackend().answer(row), row)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def answer(self, row: dict) -> TutorAnswer:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                [
                    "Қолданған ережеңді ата." if kk else "Назови правило, которым ты воспользовался.",
                    "Шешімнің тапсырма шартын қанағаттандыратынын тексер." if kk
                    else "Проверь, удовлетворяет ли твоё решение условию задачи.",
                ],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return ans

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        return json.dumps(self.answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        return self.complete(build_messages(row, fewshot), ANSWER_SCHEMA)

    def choose_plan(self, row: dict, plans: tuple[Plan, ...]) -> str:
        options = {
            f"plan{index}": {
                "focus": plan.label,
                "first_hint": plan.guide.hints[0],
                "check_question": plan.guide.question,
            }
            for index, plan in enumerate(plans, start=1)
        }
        messages = [
            {"role": "system", "content": (
                "Choose one of the reviewed tutoring plans for the learner's current difficulty. "
                "Prefer the plan that addresses the student attempt without assuming steps the student did not show. "
                "Reply with the JSON plan key only. Never compute or give the answer."
            )},
            {"role": "user", "content": (
                user_message(row) + "\n"
                + json.dumps(options, ensure_ascii=False)
            )},
        ]
        schema = {
            "type": "object",
            "properties": {"plan": {"type": "string", "enum": list(options)}},
            "required": ["plan"],
            "additionalProperties": False,
        }
        return self.complete(messages, schema, max_tokens=32)

    def complete(self, messages: list[dict], schema: dict, max_tokens: int | None = None) -> str:
        try:
            resp = self.requests.post(self.url, timeout=28, json={
                "messages": messages,
                "temperature": 0, "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
                "response_format": {"type": "json_object", "schema": schema},
                "chat_template_kwargs": {"enable_thinking": False},
            })
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"] or ""
        except (self.requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            return ""


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        self.fewshot_k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=self.fewshot_k)
        self.lessons = None if name == "rule" else LessonIndex(
            ROOT / "data" / "train.csv", ROOT / "prompts" / "subject_guides.tsv"
        )
        self.plans = PlanLibrary(ROOT / "prompts" / "grounded_plans.tsv") if name == "llamacpp" else None

    def grounded_answer(self, row: dict) -> tuple[TutorAnswer, str] | None:
        """Ask Qwen to select among applicable, verified hints."""
        if self.plans is None:
            return None

        plans, answers = [], {}
        for plan in self.plans.candidates(row):
            answer = remove_leaks(guide_answer(plan.guide, row), row)
            if is_usable(answer, row["language"]):
                plans.append(plan)
                answers[f"plan{len(plans)}"] = answer
        if not plans:
            return None

        raw = self.backend.choose_plan(row, tuple(plans))
        try:
            answer = answers[json.loads(raw)["plan"]]
        except (ValueError, KeyError, TypeError):
            answer = answers["plan1"]
        return answer, raw

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Use a checked method for a close match and Qwen for other problems."""
        candidates = self.fewshot
        if self.lessons is not None:
            guide, example = self.lessons.match(row)
            if guide is not None:
                answer = remove_leaks(guide_answer(guide, row), row)
                if is_usable(answer, row["language"]):
                    return answer, ""
            candidates = [example] if example is not None and self.fewshot_k > 0 else []

        grounded = self.grounded_answer(row)
        if grounded is not None:
            return grounded

        raw = self.backend.generate(row, candidates)
        parsed = parse_answer(raw)
        if parsed is not None:
            answer = remove_leaks(parsed, row)
            if is_usable(answer, row["language"]):
                # The model has no checked source for figures on this path. Skip
                # responses that introduce a value absent from the problem.
                given = set(NUMBER_TOKEN.findall(normalize(row["task"])))
                shown = set(NUMBER_TOKEN.findall(normalize(answer.text())))
                if self.lessons is None or shown <= given:
                    return answer, raw

        return fallback_answer(row), raw
