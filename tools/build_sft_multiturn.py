#!/usr/bin/env python3
"""Build the synthetic multi-turn SFT dataset for the 650M model.

The dataset teaches protocol and conversational memory, not capability: every dialog
is generated from a parameterised template, rendered with the shared `render_chat`,
tokenised with `tokenizer32k_special.json` and checked with `assistant_mask`.  Answers
in the memory/update/task categories require an earlier user turn; the builder proves
it by counterfactual re-render (and `tests/test_sft_multiturn.py` re-checks it from
the JSONL).

Run from `train/`:

    .venv/bin/python tools/build_sft_multiturn.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from protocol import TOOLS, parse_tool_call, render_tool_result, serialize_tool_call  # noqa: E402

from dormouse_train.data.sft import assistant_mask, render_chat  # noqa: E402
from dormouse_train.data.tokenizer import Tokenizer  # noqa: E402

__all__ = [
    "CATEGORY_COUNTS",
    "OUT_DIR",
    "SEED",
    "TOTAL",
    "build",
    "memory_counterfactual",
    "render_memory",
    "render_task",
    "render_update",
    "task_result",
]

SEED = 20261222
TOTAL = 2400
CATEGORY_COUNTS = {
    "memory": 720,
    "update": 360,
    "task": 480,
    "character": 360,
    "tool": 240,
    "clarify": 240,
}
TOKENIZER_PATH = ROOT / "tokenizer32k_special.json"
OUT_DIR = ROOT / "data-sft-multiturn"
VOCAB_SIZE = 32773
USER_ID, ASSISTANT_ID, END_ID = 32768, 32769, 32770
RESERVED = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>", "<|result|>")
BANNED = (
    "конечно",
    "отличный вопрос",
    "ты абсолютно прав",
    "давай разберёмся",
    "давай разберемся",
    "важно отметить",
    "as an ai",
    "great question",
    "i'd be happy",
    "i would be happy",
    "certainly",
    "absolutely",
)

# --- parameter pools --------------------------------------------------------------

NAMES_RU = [
    "Алексей", "Марина", "Дмитрий", "Ольга", "Игорь", "Светлана", "Павел",
    "Екатерина", "Сергей", "Анна", "Никита", "Татьяна", "Роман", "Юлия",
    "Максим", "Ирина", "Артём", "Наталья", "Кирилл", "Вера",
]
NAMES_EN = [
    "Alex", "Marina", "Dmitry", "Olga", "Igor", "Svetlana", "Pavel", "Kate",
    "Sergey", "Anna", "Nikita", "Tatyana", "Roman", "Julia", "Max", "Irina",
    "Artem", "Natalie", "Kirill", "Vera",
]
CITIES_RU = [
    "Москва", "Казань", "Новосибирск", "Екатеринбург", "Санкт-Петербург",
    "Владивосток", "Сочи", "Самара", "Калининград", "Томск", "Пермь", "Омск",
]
CITIES_EN = [
    "Moscow", "Kazan", "Novosibirsk", "Yekaterinburg", "Saint Petersburg",
    "Vladivostok", "Sochi", "Samara", "Kaliningrad", "Tomsk", "Perm", "Omsk",
]
COLORS_RU = ["красный", "синий", "зелёный", "жёлтый", "чёрный", "белый", "фиолетовый", "оранжевый", "розовый", "серый", "коричневый", "бирюзовый"]
COLORS_EN = ["red", "blue", "green", "yellow", "black", "white", "purple", "orange", "pink", "gray", "brown", "turquoise"]
FOODS_RU = ["борщ", "плов", "пельмени", "паста", "пицца", "суши", "омлет", "блины", "котлеты", "рис", "гречка", "салат"]
FOODS_EN = ["borscht", "pilaf", "dumplings", "pasta", "pizza", "sushi", "omelette", "pancakes", "cutlets", "rice", "buckwheat", "salad"]
DRINKS_RU = ["чай", "кофе", "воду", "сок", "какао", "молоко", "компот", "кефир"]
DRINKS_EN = ["tea", "coffee", "water", "juice", "cocoa", "milk", "compote", "kefir"]
PETS_RU = ["кот", "пёс", "попугай", "кролик", "хомяк"]
PETS_EN = ["cat", "dog", "parrot", "rabbit", "hamster"]
PETNAMES_RU = [
    "Барсик", "Мурка", "Шарик", "Кеша", "Снежок", "Рыжик", "Тоша", "Луна",
    "Пушок", "Макс", "Лео", "Нора", "Бублик", "Соня",
]
PETNAMES_EN = [
    "Barsik", "Murka", "Sharik", "Kesha", "Snezhok", "Ryzhik", "Tosha", "Luna",
    "Pushok", "Max", "Leo", "Nora", "Bubik", "Sonya",
]
BOOKS_RU = [
    "Мастер и Маргарита", "Преступление и наказание", "Война и мир",
    "Три товарища", "Дюна", "451 градус по Фаренгейту", "Герой нашего времени",
    "Отцы и дети", "1984", "Маленький принц", "Собачье сердце",
    "Пикник на обочине", "Граф Монте-Кристо", "Три мушкетёра",
]
BOOKS_EN = [
    "The Master and Margarita", "Crime and Punishment", "War and Peace",
    "Three Comrades", "Dune", "Fahrenheit 451", "A Hero of Our Time",
    "Fathers and Sons", "1984", "The Little Prince", "Heart of a Dog",
    "Roadside Picnic", "The Count of Monte Cristo", "The Three Musketeers",
]
GENRES_RU = [
    "джаз", "рок", "классику", "поп", "хип-хоп", "фолк", "блюз", "соул",
    "электронику", "регги", "метал", "инди", "панк", "фанк",
]
GENRES_EN = [
    "jazz", "rock", "classical music", "pop", "hip-hop", "folk", "blues", "soul",
    "electronic music", "reggae", "metal", "indie", "punk", "funk",
]
LANGS = [
    "Python", "Rust", "Go", "SQL", "JavaScript", "C++", "Java", "Kotlin",
    "TypeScript", "Scala", "Ruby", "PHP", "C#", "Lua",
]
PROJECTS_RU = [
    "Атлас", "Маяк", "Вектор", "Пульс", "Компас", "Кедр", "Феникс", "Орион",
    "Гранит", "Эфир",
]
PROJECTS_EN = [
    "Atlas", "Beacon", "Vector", "Pulse", "Compass", "Cedar", "Phoenix", "Orion",
    "Granite", "Ether",
]
TEAMS_RU = [
    "Сокол", "Маяк", "Вектор", "Орбита", "Кедр", "Импульс", "Гроза", "Факел",
    "Рубин", "Альфа", "Зенит", "Луч", "Титан", "Волна",
]
TEAMS_EN = [
    "Falcon", "Beacon", "Vector", "Orbit", "Cedar", "Impulse", "Storm", "Torch",
    "Ruby", "Alpha", "Zenith", "Ray", "Titan", "Wave",
]
MONTHS_RU = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]
MONTHS_EN = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
DATES_SHORT = {
    "ru": [f"{d} {MONTHS_RU[m]}" for m in range(12) for d in (3, 11, 19, 27)],
    "en": [f"{MONTHS_EN[m]} {d}" for m in range(12) for d in (3, 11, 19, 27)],
}
NUMBERS = [
    "7", "12", "17", "23", "29", "34", "41", "48", "53", "61", "68", "74",
    "79", "85", "92", "103", "118", "127", "134", "149", "156", "168", "173",
    "182", "191", "204", "217", "229", "238", "246", "255", "263", "274",
    "281", "296", "308", "319", "327", "336", "345",
]
BUDGETS = {
    "ru": [f"{n} руб." for n in range(1200, 5001, 200)],
    "en": [f"{n} RUB" for n in range(1200, 5001, 200)],
}
TASK_ITEMS = {
    "ru": ["яблоки", "груши", "тетради", "ручки", "булочки", "бананы"],
    "en": ["apples", "pears", "notebooks", "pens", "buns", "bananas"],
}
FILLERS = {
    "ru": [
        ("спасибо", "не за что."),
        ("ок", "ага."),
        ("хорошо", "ок."),
        ("спасибо за информацию", "не за что."),
    ],
    "en": [
        ("thanks", "no problem."),
        ("ok", "sure."),
        ("got it", "ok."),
        ("thanks for the info", "no problem."),
    ],
}
ACKS = {
    "ru": ["Хорошо, запомнил.", "Записал.", "Понял, держу в голове."],
    "en": ["Okay, noted.", "Got it.", "Noted."],
}
CASUAL_ACKS = {
    "ru": ["ага, запомнил.", "ок, записал.", "запомнил."],
    "en": ["got it.", "ok, noted.", "noted."],
}
FORMAL_ACKS = {
    "ru": ["Хорошо, записал.", "Принято.", "Понял, учту."],
    "en": ["Understood, I will remember that.", "Noted.", "Very well, noted."],
}
TASK_ACKS = {
    "ru": ["Хорошо, считаю.", "Принял, данные вижу.", "Понял, сейчас посчитаю."],
    "en": ["Okay, counting.", "Got it.", "Noted, I'll do the math."],
}
CASUAL_TASK_ACKS = {
    "ru": ["ок, щас посчитаю.", "сейчас.", "принял, считаю."],
    "en": ["ok, counting.", "on it.", "got it, doing the math."],
}
FORMAL_TASK_ACKS = {
    "ru": ["Принято, выполняю расчёт.", "Данные получены, расчёт будет выполнен."],
    "en": ["Understood, I will run the calculation.", "Received; calculating."],
}
CASUAL_STMT_PREFIX = {
    "ru": ["слушай, ", "короче, ", "ну, ", "блин, "],
    "en": ["hey, ", "so, ", "ok so, ", "yo, "],
}
CASUAL_Q_PREFIX = {
    "ru": ["слушай, ", "ну ", "короче, "],
    "en": ["hey, ", "so ", "quick: "],
}
FORMAL_OPEN = {
    "ru": ["Здравствуйте. ", "Добрый день. "],
    "en": ["Hello. ", "Good afternoon. "],
}
FORMAL_ASK = {"ru": "Подскажите, пожалуйста, ", "en": "Please tell me: "}
MEM_FORMAL_ANS = {
    "name": {"ru": "Вас зовут {fact}.", "en": "Your name is {fact}."},
    "city": {"ru": "Вы живёте в городе {fact}.", "en": "You live in {fact}."},
    "color": {"ru": "Ваш любимый цвет — {fact}.", "en": "Your favorite color is {fact}."},
    "food": {"ru": "Ваше любимое блюдо — {fact}.", "en": "Your favorite food is {fact}."},
    "drink": {"ru": "Вы пьёте по утрам {fact}.", "en": "You drink {fact} in the morning."},
    "pet": {"ru": "Вашего питомца зовут {fact}.", "en": "Your {pet}'s name is {fact}."},
    "book": {"ru": "Ваша любимая книга — «{fact}».", "en": "Your favorite book is \"{fact}\"."},
    "genre": {"ru": "Вы слушаете в основном {fact}.", "en": "You mostly listen to {fact}."},
    "lang": {"ru": "Вы пишете на {fact}.", "en": "You write in {fact}."},
    "birthday": {"ru": "Ваш день рождения — {fact}.", "en": "Your birthday is {fact}."},
    "budget": {"ru": "Ваш бюджет на поездку — {fact}.", "en": "Your trip budget is {fact}."},
    "deadline": {"ru": "Проект {project} нужно сдать {fact}.", "en": "Project {project} is due {fact}."},
    "number": {"ru": "Ваше любимое число — {fact}.", "en": "Your favorite number is {fact}."},
    "team": {"ru": "Вы работаете в команде {fact}.", "en": "You work on team {fact}."},
}
TASK_FILLERS = {
    "ru": [
        ("только без округления", "ок, точно."),
        ("посчитай точно", "понял, без округления."),
        ("ничего не забудь", "не забуду."),
    ],
    "en": [
        ("don't round it", "ok, exact."),
        ("be precise", "got it, no rounding."),
        ("don't forget anything", "won't."),
    ],
}
HUMOR_QUIPS = {
    "memory": {
        "ru": ["память пока работает.", "вроде не забыл.", "записал в голову, не в блокнот."],
        "en": ["memory still works.", "didn't forget.", "kept it in my head, not a sticky note."],
    },
    "update": {
        "ru": ["старое вычеркнул.", "прошлое не вспоминаю.", "склероз отменяется."],
        "en": ["old one scratched.", "not looking back.", "memory updated, no lost files."],
    },
    "task": {
        "ru": ["считал сам.", "калькулятор не понадобился.", "магия не участвовала."],
        "en": ["did the math myself.", "no calculator needed.", "no magic involved."],
    },
    "tool": {
        "ru": ["файл на месте.", "без лишних движений.", "работает."],
        "en": ["file's there.", "no drama.", "works."],
    },
    "clarify": {
        "ru": ["даже за печеньку.", "не сегодня и не завтра.", "тут я скучный."],
        "en": ["even for a cookie.", "not today, not tomorrow.", "boring but firm here."],
    },
}
HUMOR_FORMAL_QUIPS = {
    "memory": {
        "ru": ["Память работает исправно.", "Данные сохранены.", "Запись не потеряна."],
        "en": ["Memory is functioning.", "Data retained.", "Record kept."],
    },
    "update": {
        "ru": ["Старые данные удалены.", "Обновление применено.", "Запись обновлена."],
        "en": ["Old data removed.", "Update applied.", "Record updated."],
    },
    "task": {
        "ru": ["Расчёт выполнен вручную.", "Без калькулятора.", "Проверка выполнена."],
        "en": ["Calculated by hand.", "No calculator used.", "Checked."],
    },
    "tool": {
        "ru": ["Операция выполнена.", "Готово."],
        "en": ["Operation completed.", "Done."],
    },
    "clarify": {
        "ru": ["Ответ остаётся прежним.", "Без исключений."],
        "en": ["The answer stands.", "No exceptions."],
    },
}
CHAR_FORMAL_QUIPS = {
    "ru": {
        "bad_business": "Гарантий не выдаю.",
        "dont_know": "Без данных не предполагаю.",
        "false_claim": "Проверяйте источник.",
        "anti_flattery": "Оценка остаётся прежней.",
    },
    "en": {
        "bad_business": "I do not give guarantees.",
        "dont_know": "I do not speculate without data.",
        "false_claim": "Please verify the source.",
        "anti_flattery": "The assessment stands.",
    },
}


def _pick(rng: random.Random, seq: list[Any]) -> Any:
    return seq[rng.randrange(len(seq))]


def _has_value(text: str, value: str) -> bool:
    """Match a parameter value as a whole token, not as a substring of another word."""
    return re.search(r"(?<![\w])" + re.escape(value) + r"(?![\w])", text) is not None


def _clean(text: str) -> str:
    for marker in RESERVED:
        text = text.replace(marker, marker.replace("|", " |"))
    return text


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _messages(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for user, assistant in pairs:
        out.append({"role": "user", "content": _clean(user)})
        out.append({"role": "assistant", "content": _clean(assistant)})
    return out


def _append_quip(text: str, category: str, lang: str, rng: random.Random, register: str = "neutral") -> str:
    pool = HUMOR_FORMAL_QUIPS[category][lang] if register == "formal" else HUMOR_QUIPS[category][lang]
    return f"{text} {_pick(rng, pool)}"


def _cap_first(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _registers(params: dict[str, Any], turns: int) -> list[str]:
    seq = params.get("register_sequence")
    if isinstance(seq, list) and len(seq) >= turns:
        return [str(x) for x in seq[:turns]]
    reg = str(params.get("register", "neutral"))
    return [reg] * turns


def _format_user(text: str, lang: str, register: str, rng: random.Random, *, question: bool) -> str:
    if register == "casual":
        if question:
            return _pick(rng, CASUAL_Q_PREFIX[lang]) + text
        return _pick(rng, CASUAL_STMT_PREFIX[lang]) + text
    if register == "formal":
        if question:
            text = text.removeprefix("напомни, ").removeprefix("напомни ").removeprefix("remind me, ").removeprefix("remind me of ").removeprefix("remind me ")
        else:
            text = text.removeprefix("кстати, ").removeprefix("by the way, ").removeprefix("by the way ")
        text = _cap_first(text)
        if question:
            return FORMAL_ASK[lang] + text[:1].lower() + text[1:]
        return _pick(rng, FORMAL_OPEN[lang]) + text
    return _cap_first(text)


def _format_assistant(text: str, lang: str, register: str, rng: random.Random) -> str:
    if register == "casual":
        return text
    return _cap_first(text)


def _ack_for(lang: str, register: str, rng: random.Random, *, task: bool = False) -> str:
    pools = (
        (CASUAL_TASK_ACKS if task else CASUAL_ACKS)
        if register == "casual"
        else (FORMAL_TASK_ACKS if task else FORMAL_ACKS)
        if register == "formal"
        else (TASK_ACKS if task else ACKS)
    )
    return _pick(rng, pools[lang])


# --- memory -----------------------------------------------------------------------

MEM_SPECS: dict[str, dict[str, Any]] = {
    "name": {
        "pool": {"ru": NAMES_RU, "en": NAMES_EN},
        "aux": {},
        "stmt": {
            "ru": ["меня зовут {fact}.", "кстати, меня зовут {fact}."],
            "en": ["my name is {fact}.", "by the way, my name is {fact}."],
        },
        "q": {
            "ru": ["как меня зовут?", "напомни, как меня зовут."],
            "en": ["what is my name?", "remind me, what is my name?"],
        },
        "ans": {
            "ru": ["тебя зовут {fact}.", "ты — {fact}."],
            "en": ["your name is {fact}.", "you're {fact}."],
        },
    },
    "city": {
        "pool": {"ru": CITIES_RU, "en": CITIES_EN},
        "aux": {},
        "stmt": {
            "ru": ["я живу в городе {fact}.", "сейчас я живу в городе {fact}."],
            "en": ["i live in {fact}.", "i'm in {fact} right now."],
        },
        "q": {
            "ru": ["в каком городе я живу?", "напомни, в каком городе я живу."],
            "en": ["what city do i live in?", "remind me, which city do i live in?"],
        },
        "ans": {
            "ru": ["ты живёшь в городе {fact}.", "твой город — {fact}."],
            "en": ["you live in {fact}.", "your city is {fact}."],
        },
    },
    "color": {
        "pool": {"ru": COLORS_RU, "en": COLORS_EN},
        "aux": {},
        "stmt": {
            "ru": ["мой любимый цвет — {fact}.", "кстати, любимый цвет у меня {fact}."],
            "en": ["my favorite color is {fact}.", "by the way, my favorite color is {fact}."],
        },
        "q": {
            "ru": ["какой у меня любимый цвет?", "напомни мой любимый цвет."],
            "en": ["what is my favorite color?", "remind me of my favorite color."],
        },
        "ans": {
            "ru": ["твой любимый цвет — {fact}.", "любимый цвет у тебя {fact}."],
            "en": ["your favorite color is {fact}.", "it's {fact}."],
        },
    },
    "food": {
        "pool": {"ru": FOODS_RU, "en": FOODS_EN},
        "aux": {},
        "stmt": {
            "ru": ["моё любимое блюдо — {fact}.", "больше всего я люблю {fact}."],
            "en": ["my favorite food is {fact}.", "i like {fact} best."],
        },
        "q": {
            "ru": ["какое у меня любимое блюдо?", "напомни, что я больше всего люблю."],
            "en": ["what is my favorite food?", "remind me what i like best."],
        },
        "ans": {
            "ru": ["твоё любимое блюдо — {fact}.", "ты любишь {fact}."],
            "en": ["your favorite food is {fact}.", "you like {fact} best."],
        },
    },
    "drink": {
        "pool": {"ru": DRINKS_RU, "en": DRINKS_EN},
        "aux": {},
        "stmt": {
            "ru": ["я пью по утрам {fact}.", "по утрам я пью {fact}."],
            "en": ["i drink {fact} in the morning.", "in the morning i drink {fact}."],
        },
        "q": {
            "ru": ["что я пью по утрам?", "напомни, что я пью по утрам."],
            "en": ["what do i drink in the morning?", "remind me what i drink in the morning."],
        },
        "ans": {
            "ru": ["ты пьёшь по утрам {fact}.", "по утрам ты пьёшь {fact}."],
            "en": ["you drink {fact} in the morning.", "it's {fact}."],
        },
    },
    "pet": {
        "pool": {"ru": PETNAMES_RU, "en": PETNAMES_EN},
        "aux": {"pet": {"ru": PETS_RU, "en": PETS_EN}},
        "stmt": {
            "ru": ["у меня есть {pet} по кличке {fact}.", "дома у меня живёт {pet} по имени {fact}."],
            "en": ["i have a {pet} named {fact}.", "my {pet}'s name is {fact}."],
        },
        "q": {
            "ru": ["как зовут моего питомца?", "напомни кличку моего питомца."],
            "en": ["what is my pet's name?", "remind me of my pet's name."],
        },
        "ans": {
            "ru": ["кличка питомца — {fact}.", "питомца зовут {fact}."],
            "en": ["your {pet}'s name is {fact}.", "your pet is {fact}."],
        },
    },
    "book": {
        "pool": {"ru": BOOKS_RU, "en": BOOKS_EN},
        "aux": {},
        "stmt": {
            "ru": ["моя любимая книга — «{fact}».", "кстати, любимая книга у меня — «{fact}»."],
            "en": ["my favorite book is \"{fact}\".", "by the way, my favorite book is \"{fact}\"."],
        },
        "q": {
            "ru": ["какая у меня любимая книга?", "напомни мою любимую книгу."],
            "en": ["what is my favorite book?", "remind me of my favorite book."],
        },
        "ans": {
            "ru": ["твоя любимая книга — «{fact}».", "это «{fact}»."],
            "en": ["your favorite book is \"{fact}\".", "it's \"{fact}\"."],
        },
    },
    "genre": {
        "pool": {"ru": GENRES_RU, "en": GENRES_EN},
        "aux": {},
        "stmt": {
            "ru": ["я слушаю в основном {fact}.", "в основном я слушаю {fact}."],
            "en": ["i mostly listen to {fact}.", "mostly i listen to {fact}."],
        },
        "q": {
            "ru": ["какую музыку я слушаю?", "напомни, что я слушаю."],
            "en": ["what music do i listen to?", "remind me what i listen to."],
        },
        "ans": {
            "ru": ["ты слушаешь в основном {fact}.", "в основном {fact}."],
            "en": ["you mostly listen to {fact}.", "mostly {fact}."],
        },
    },
    "lang": {
        "pool": {"ru": LANGS, "en": LANGS},
        "aux": {},
        "stmt": {
            "ru": ["я пишу на {fact}.", "кстати, я пишу на {fact}."],
            "en": ["i write in {fact}.", "by the way, i code in {fact}."],
        },
        "q": {
            "ru": ["на каком языке я пишу?", "напомни, на каком языке я пишу."],
            "en": ["what language do i write in?", "remind me what language i use."],
        },
        "ans": {
            "ru": ["ты пишешь на {fact}.", "на {fact}."],
            "en": ["you write in {fact}.", "it's {fact}."],
        },
    },
    "birthday": {
        "pool": DATES_SHORT,
        "aux": {},
        "stmt": {
            "ru": ["у меня день рождения {fact}.", "мой день рождения — {fact}."],
            "en": ["my birthday is {fact}.", "my birthday is on {fact}."],
        },
        "q": {
            "ru": ["когда у меня день рождения?", "напомни дату моего дня рождения."],
            "en": ["when is my birthday?", "remind me of my birthday date."],
        },
        "ans": {
            "ru": ["твой день рождения — {fact}.", "день рождения — {fact}."],
            "en": ["your birthday is {fact}.", "it's {fact}."],
        },
    },
    "budget": {
        "pool": BUDGETS,
        "aux": {},
        "stmt": {
            "ru": ["мой бюджет на поездку — {fact}.", "на поездку у меня {fact}."],
            "en": ["my trip budget is {fact}.", "i have {fact} for the trip."],
        },
        "q": {
            "ru": ["какой у меня бюджет на поездку?", "напомни мой бюджет на поездку."],
            "en": ["what is my trip budget?", "remind me of my trip budget."],
        },
        "ans": {
            "ru": ["твой бюджет на поездку — {fact}.", "на поездку у тебя {fact}."],
            "en": ["your trip budget is {fact}.", "you have {fact} for the trip."],
        },
    },
    "deadline": {
        "pool": DATES_SHORT,
        "aux": {"project": {"ru": PROJECTS_RU, "en": PROJECTS_EN}},
        "stmt": {
            "ru": ["проект {project} нужно сдать {fact}.", "дедлайн проекта {project} — {fact}."],
            "en": ["project {project} is due {fact}.", "the deadline for {project} is {fact}."],
        },
        "q": {
            "ru": ["когда нужно сдать проект {project}?", "напомни дедлайн проекта {project}."],
            "en": ["when is project {project} due?", "remind me of the deadline for {project}."],
        },
        "ans": {
            "ru": ["проект {project} нужно сдать {fact}.", "дедлайн {project} — {fact}."],
            "en": ["project {project} is due {fact}.", "the {project} deadline is {fact}."],
        },
    },
    "number": {
        "pool": {"ru": NUMBERS, "en": NUMBERS},
        "aux": {},
        "stmt": {
            "ru": ["моё любимое число — {fact}.", "кстати, моё любимое число — {fact}."],
            "en": ["my favorite number is {fact}.", "by the way, my favorite number is {fact}."],
        },
        "q": {
            "ru": ["какое у меня любимое число?", "напомни моё любимое число."],
            "en": ["what is my favorite number?", "remind me of my favorite number."],
        },
        "ans": {
            "ru": ["твоё любимое число — {fact}.", "это {fact}."],
            "en": ["your favorite number is {fact}.", "it's {fact}."],
        },
    },
    "team": {
        "pool": {"ru": TEAMS_RU, "en": TEAMS_EN},
        "aux": {},
        "stmt": {
            "ru": ["я работаю в команде {fact}.", "наша команда называется {fact}."],
            "en": ["i work on team {fact}.", "our team is called {fact}."],
        },
        "q": {
            "ru": ["в какой команде я работаю?", "напомни название моей команды."],
            "en": ["which team do i work on?", "remind me of my team name."],
        },
        "ans": {
            "ru": ["ты работаешь в команде {fact}.", "твоя команда — {fact}."],
            "en": ["you work on team {fact}.", "your team is {fact}."],
        },
    },
}
MEM_ORDER = list(MEM_SPECS)
UPDATE_FAMILIES = [
    "color", "city", "drink", "food", "book", "lang",
    "birthday", "budget", "deadline", "number", "team", "genre",
]


def _mem_format(template: str, fact: str, aux: dict[str, str]) -> str:
    return template.format(fact=fact, **aux)


def render_memory(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    spec = MEM_SPECS[params["family"]]
    fact = params["fact"]
    aux = params.get("aux") or {}
    variant = int(params.get("variant", 0))
    stmts = spec["stmt"][lang]
    qs = spec["q"][lang]
    anss = spec["ans"][lang]
    reg_stmt, reg_q = _registers(params, 2)
    rng = random.Random(f"reg:{params.get('id', '')}")
    statement = _format_user(_mem_format(stmts[variant % len(stmts)], fact, aux), lang, reg_stmt, rng, question=False)
    question = _format_user(_mem_format(qs[variant % len(qs)], fact, aux), lang, reg_q, rng, question=True)
    ack = _ack_for(lang, reg_stmt, rng)
    if reg_q == "formal":
        answer = _mem_format(MEM_FORMAL_ANS[params["family"]][lang], fact, aux)
    else:
        answer = _format_assistant(_mem_format(anss[variant % len(anss)], fact, aux), lang, reg_q, rng)
    if params.get("humor"):
        answer = _append_quip(answer, "memory", lang, random.Random(f"quip:{params.get('id', '')}"), reg_q)
    messages = [
        {"role": "user", "content": statement},
        {"role": "assistant", "content": ack},
    ]
    filler = params.get("filler")
    if filler is not None:
        f_user, f_assistant = FILLERS[lang][filler % len(FILLERS[lang])]
        if reg_stmt != "casual":
            f_user, f_assistant = _cap_first(f_user), _cap_first(f_assistant)
        messages.append({"role": "user", "content": f_user})
        messages.append({"role": "assistant", "content": f_assistant})
    messages.append({"role": "user", "content": question})
    messages.append({"role": "assistant", "content": answer})
    return messages


def _other_value(rng: random.Random, pool: list[str], current: str) -> str:
    choices = [value for value in pool if value != current]
    return _pick(rng, choices)


def memory_counterfactual(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    """Re-render a memory dialog with the early fact swapped; its answer must change."""
    alt = dict(params)
    alt["fact"] = params["fact_alt"]
    alt["id"] = f"{params.get('id', '')}:cf"
    alt["humor"] = False
    return render_memory(lang, alt)


def _make_memory(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = MEM_ORDER[idx % len(MEM_ORDER)]
    spec = MEM_SPECS[family]
    pool = spec["pool"][lang]
    fact = _pick(rng, pool)
    aux_pools = spec.get("aux", {})
    aux = {key: _pick(rng, pools[lang]) for key, pools in aux_pools.items()}
    variant = rng.randrange(100)
    filler = rng.randrange(len(FILLERS[lang])) if idx % 5 in (0, 1) else None
    humor = idx % 4 == 0
    fact_alt = _other_value(rng, pool, fact)
    params: dict[str, Any] = {
        "id": dialog_id,
        "family": family,
        "variant": variant,
        "fact": fact,
        "fact_alt": fact_alt,
        "aux": aux,
        "filler": filler,
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral"],
    }
    messages = render_memory(lang, params)
    counter = memory_counterfactual(lang, params)
    original_answer = messages[-1]["content"]
    counter_answer = counter[-1]["content"]
    assert original_answer != counter_answer
    assert _has_value(original_answer, fact)
    assert _has_value(counter_answer, fact_alt)
    check = {
        "fact": fact,
        "fact_alt": fact_alt,
        "early_user_index": 0,
        "question_index": len(messages) - 2,
        "answer_index": len(messages) - 1,
    }
    return {
        "category": "memory",
        "lang": lang,
        "template": f"memory/{family}",
        "messages": messages,
        "params": params,
        "check": check,
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral"],
    }


# --- update / forget --------------------------------------------------------------

def render_update(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    spec = MEM_SPECS[params["family"]]
    old = params["old"]
    new = params["new"]
    aux = params.get("aux") or {}
    variant = int(params.get("variant", 0))
    stmts = spec["stmt"][lang]
    qs = spec["q"][lang]
    anss = spec["ans"][lang]
    reg_stmt, reg_update, reg_q = _registers(params, 3)
    rng = random.Random(f"reg:{params.get('id', '')}")
    statement = _format_user(_mem_format(stmts[variant % len(stmts)], old, aux), lang, reg_stmt, rng, question=False)
    question = _format_user(_mem_format(qs[variant % len(qs)], new, aux), lang, reg_q, rng, question=True)
    if reg_q == "formal":
        answer = _mem_format(MEM_FORMAL_ANS[params["family"]][lang], new, aux)
    else:
        answer = _format_assistant(_mem_format(anss[variant % len(anss)], new, aux), lang, reg_q, rng)
    if params.get("humor"):
        answer = _append_quip(answer, "update", lang, random.Random(f"quip:{params.get('id', '')}"), reg_q)
    updates = {
        "ru": [
            "забудь про «{old}». теперь «{new}».",
            "я передумал: теперь «{new}», а не «{old}».",
            "обнови: было «{old}», стало «{new}».",
        ],
        "en": [
            "forget \"{old}\". it's \"{new}\" now.",
            "actually, change that: \"{new}\", not \"{old}\".",
            "update: it was \"{old}\", now it's \"{new}\".",
        ],
    }[lang]
    confirms = {
        "ru": ["ок, обновил.", "принял.", "готово, старое убрал."],
        "en": ["ok, updated.", "noted.", "done, old one removed."],
    }[lang]
    formal_updates = {
        "ru": [
            "Прошу обновить: было «{old}», стало «{new}».",
            "Уточняю: теперь «{new}», а не «{old}».",
        ],
        "en": [
            "Please update: it was \"{old}\", it is now \"{new}\".",
            "Correction: it is \"{new}\", not \"{old}\".",
        ],
    }
    formal_confirms = {
        "ru": ["Принято, обновляю.", "Хорошо, данные обновлены."],
        "en": ["Understood, updating.", "Noted, the data has been updated."],
    }
    update = updates[variant % len(updates)].format(old=old, new=new)
    if reg_update == "casual":
        update = _format_user(update, lang, "casual", rng, question=False)
        confirm = _pick(rng, confirms)
    elif reg_update == "formal":
        update = _format_user(formal_updates[lang][variant % len(formal_updates[lang])].format(old=old, new=new), lang, "formal", rng, question=False)
        confirm = _pick(rng, formal_confirms[lang])
    else:
        update = _format_user(update, lang, "neutral", rng, question=False)
        confirm = _cap_first(_pick(rng, confirms))
    ack = _ack_for(lang, reg_stmt, rng)
    return [
        {"role": "user", "content": statement},
        {"role": "assistant", "content": ack},
        {"role": "user", "content": update},
        {"role": "assistant", "content": confirm},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def update_counterfactual(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    alt = dict(params)
    alt["new"] = params["new_alt"]
    alt["id"] = f"{params.get('id', '')}:cf"
    alt["humor"] = False
    return render_update(lang, alt)


def _make_update(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = UPDATE_FAMILIES[idx % len(UPDATE_FAMILIES)]
    spec = MEM_SPECS[family]
    pool = spec["pool"][lang]
    old = _pick(rng, pool)
    new = _other_value(rng, pool, old)
    new_alt = _other_value(rng, [v for v in pool if v != old], new)
    aux_pools = spec.get("aux", {})
    aux = {key: _pick(rng, pools[lang]) for key, pools in aux_pools.items()}
    variant = rng.randrange(100)
    humor = idx % 4 == 0
    params: dict[str, Any] = {
        "id": dialog_id,
        "family": family,
        "variant": variant,
        "old": old,
        "new": new,
        "new_alt": new_alt,
        "aux": aux,
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral", "neutral"],
    }
    messages = render_update(lang, params)
    counter = update_counterfactual(lang, params)
    assert messages[-1]["content"] != counter[-1]["content"]
    assert _has_value(messages[-1]["content"], new)
    assert not _has_value(messages[-1]["content"], old)
    assert not _has_value(messages[0]["content"], new)
    assert _has_value(messages[2]["content"], old)
    check = {
        "old": old,
        "new": new,
        "new_alt": new_alt,
        "early_user_index": 0,
        "update_index": 2,
        "question_index": 4,
        "answer_index": 5,
    }
    return {
        "category": "update",
        "lang": lang,
        "template": f"update/{family}",
        "messages": messages,
        "params": params,
        "check": check,
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral", "neutral"],
    }


# --- multi-turn task / calculation ------------------------------------------------

TASK_FAMILIES = [
    "shopping_total", "budget_left", "travel_arrival", "discount", "pages_avg",
    "speed_time", "bill_split", "date_deadline", "packs_total", "work_rate",
    "perimeter", "multi_discount",
]


def _fmt_time(total_minutes: int) -> str:
    total_minutes %= 24 * 60
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def _fmt_date(day: date, lang: str) -> str:
    if lang == "ru":
        return f"{day.day} {MONTHS_RU[day.month - 1]} {day.year}"
    return f"{MONTHS_EN[day.month - 1]} {day.day}, {day.year}"


def task_result(params: dict[str, Any]) -> str:
    family = params["family"]
    if family == "shopping_total":
        value = int(params["n1"]) * int(params["p1"]) + int(params["n2"]) * int(params["p2"])
        return str(value)
    if family == "budget_left":
        value = int(params["budget"]) - int(params["cost1"]) - int(params["cost2"])
        return str(value)
    if family == "travel_arrival":
        depart = int(params["depart_h"]) * 60 + int(params["depart_m"])
        return _fmt_time(depart + int(params["dur_min"]) + int(params["stop_min"]))
    if family == "discount":
        price = int(params["price"])
        return str(price * (100 - int(params["pct"])) // 100)
    if family == "pages_avg":
        return str((int(params["p1"]) + int(params["p2"]) + int(params["p3"])) // 3)
    if family == "speed_time":
        return str(int(params["dist"]) // int(params["speed"]))
    if family == "bill_split":
        people = int(params["people"])
        k = int(params["total"]) // (100 * people)
        return str(k * (100 + int(params["tip"])))
    if family == "date_deadline":
        start = date.fromisoformat(params["start"])
        end = start + timedelta(days=int(params["days"]))
        return _fmt_date(end, params["lang"])
    if family == "packs_total":
        return str(int(params["packs"]) * int(params["per_pack"]))
    if family == "work_rate":
        return str((int(params["a"]) + int(params["b"])) * int(params["h"]))
    if family == "perimeter":
        return str(2 * (int(params["w"]) + int(params["h"])))
    if family == "multi_discount":
        subtotal = int(params["price"]) * int(params["qty"])
        return str(subtotal - subtotal * int(params["pct"]) // 100)
    raise ValueError(f"unknown task family {family!r}")


def _gen_task(family: str, lang: str, rng: random.Random) -> dict[str, Any]:
    if family == "shopping_total":
        return {
            "family": family, "lang": lang,
            "item1": _pick(rng, TASK_ITEMS[lang]), "item2": _pick(rng, TASK_ITEMS[lang]),
            "n1": rng.randint(2, 5), "n2": rng.randint(2, 5),
            "p1": rng.randrange(10, 91, 5), "p2": rng.randrange(10, 91, 5),
        }
    if family == "budget_left":
        budget = rng.randrange(1000, 5001, 100)
        cost1 = rng.randrange(100, 801, 50)
        cost2 = rng.randrange(100, 801, 50)
        if budget - cost1 - cost2 < 100:
            cost2 = max(50, budget - cost1 - 100)
        return {
            "family": family, "lang": lang, "budget": budget, "cost1": cost1, "cost2": cost2,
            "item1": _pick(rng, TASK_ITEMS[lang]), "item2": _pick(rng, TASK_ITEMS[lang]),
        }
    if family == "travel_arrival":
        return {
            "family": family, "lang": lang,
            "depart_h": rng.randint(7, 15), "depart_m": rng.choice([0, 15, 30, 45]),
            "dur_min": rng.randrange(30, 181, 10), "stop_min": rng.randrange(5, 31, 5),
        }
    if family == "discount":
        return {
            "family": family, "lang": lang,
            "price": rng.randrange(500, 5001, 100),
            "pct": rng.choice([5, 10, 15, 20, 25, 30, 40, 50]),
        }
    if family == "pages_avg":
        p1 = rng.randint(12, 40)
        p2 = rng.randint(12, 40)
        p3 = rng.randint(12, 40)
        p3 += (3 - (p1 + p2 + p3) % 3) % 3
        return {"family": family, "lang": lang, "p1": p1, "p2": p2, "p3": p3}
    if family == "speed_time":
        speed = rng.choice([40, 50, 60, 80])
        hours = rng.randint(1, 4)
        return {"family": family, "lang": lang, "speed": speed, "hours": hours, "dist": speed * hours}
    if family == "bill_split":
        people = rng.randint(2, 6)
        k = rng.randint(5, 15)
        return {
            "family": family, "lang": lang, "people": people, "total": 100 * people * k,
            "tip": rng.choice([0, 5, 10, 15, 20]),
        }
    if family == "date_deadline":
        start = date(2026, rng.randint(1, 12), rng.randint(1, 28))
        return {
            "family": family, "lang": lang, "start": start.isoformat(),
            "days": rng.randint(5, 60), "start_text": _fmt_date(start, lang),
        }
    if family == "packs_total":
        return {"family": family, "lang": lang, "packs": rng.randint(3, 12), "per_pack": rng.randint(6, 24)}
    if family == "work_rate":
        return {"family": family, "lang": lang, "a": rng.randint(3, 15), "b": rng.randint(3, 15), "h": rng.randint(2, 8)}
    if family == "perimeter":
        return {"family": family, "lang": lang, "w": rng.randint(3, 12), "h": rng.randint(3, 12)}
    if family == "multi_discount":
        return {
            "family": family, "lang": lang, "price": rng.randrange(50, 501, 10),
            "qty": rng.randint(2, 8), "pct": rng.choice([5, 10, 15, 20, 25, 30]),
        }
    raise ValueError(f"unknown task family {family!r}")


def render_task(lang: str, params: dict[str, Any]) -> tuple[list[dict[str, str]], str, list[str]]:
    family = params["family"]
    res = task_result(params)
    required: list[str] = []
    if lang == "ru":
        if family == "shopping_total":
            statement = (
                f"в корзине: {params['item1']} — {params['n1']} шт. по {params['p1']} руб., "
                f"{params['item2']} — {params['n2']} шт. по {params['p2']} руб."
            )
            question = "по данным выше, сколько всего стоит покупка?"
            a = int(params["n1"]) * int(params["p1"])
            b = int(params["n2"]) * int(params["p2"])
            solution = f"1) {params['n1']}×{params['p1']}={a} руб.\n2) {params['n2']}×{params['p2']}={b} руб.\nитого: {a}+{b}={res} руб."
            required = [str(params["n1"]), str(params["n2"]), str(params["p1"]), str(params["p2"])]
        elif family == "budget_left":
            statement = (
                f"у меня было {params['budget']} руб. я потратил {params['cost1']} руб. на {params['item1']} "
                f"и {params['cost2']} руб. на {params['item2']}."
            )
            question = "по данным выше, сколько денег осталось?"
            step1 = int(params["budget"]) - int(params["cost1"])
            solution = f"1) {params['budget']}−{params['cost1']}={step1} руб.\n2) {step1}−{params['cost2']}={res} руб."
            required = [str(params["budget"]), str(params["cost1"]), str(params["cost2"])]
        elif family == "travel_arrival":
            depart = f"{int(params['depart_h']):02d}:{int(params['depart_m']):02d}"
            statement = (
                f"я выехал в {depart}. дорога занимает {params['dur_min']} минут, "
                f"и ещё {params['stop_min']} минут уйдёт на остановку."
            )
            question = "по данным выше, во сколько я приеду?"
            after = int(params["depart_h"]) * 60 + int(params["depart_m"]) + int(params["dur_min"])
            solution = (
                f"1) {depart}+{params['dur_min']} мин={_fmt_time(after)}\n"
                f"2) {_fmt_time(after)}+{params['stop_min']} мин={res}"
            )
            required = [depart, str(params["dur_min"]), str(params["stop_min"])]
        elif family == "discount":
            statement = f"товар стоит {params['price']} руб., на него скидка {params['pct']}%."
            question = "по данным выше, сколько я заплачу?"
            discount = int(params["price"]) * int(params["pct"]) // 100
            solution = (
                f"1) скидка: {params['price']}×{params['pct']}%={discount} руб.\n"
                f"2) {params['price']}−{discount}={res} руб."
            )
            required = [str(params["price"]), str(params["pct"])]
        elif family == "pages_avg":
            statement = f"за три дня прочитано страниц: {params['p1']}, {params['p2']}, {params['p3']}."
            question = "по данным выше, сколько страниц в среднем я читал в день?"
            total = int(params["p1"]) + int(params["p2"]) + int(params["p3"])
            solution = f"1) сумма: {params['p1']}+{params['p2']}+{params['p3']}={total}\n2) {total}÷3={res} стр./день."
            required = [str(params["p1"]), str(params["p2"]), str(params["p3"])]
        elif family == "speed_time":
            statement = f"расстояние {params['dist']} км, скорость {params['speed']} км/ч."
            question = "по данным выше, сколько времени займёт путь?"
            solution = f"{params['dist']}÷{params['speed']}={res} ч."
            required = [str(params["dist"]), str(params["speed"])]
        elif family == "bill_split":
            statement = f"счёт {params['total']} руб. на {params['people']} чел., чаевые {params['tip']}%."
            question = "по данным выше, сколько с каждого?"
            total_tip = int(params["total"]) * (100 + int(params["tip"])) // 100
            solution = (
                f"1) с чаевыми: {params['total']}×{100 + int(params['tip'])}%={total_tip} руб.\n"
                f"2) {total_tip}÷{params['people']}={res} руб."
            )
            required = [str(params["total"]), str(params["people"]), str(params["tip"])]
        elif family == "date_deadline":
            statement = f"сегодня {params['start_text']}, дедлайн через {params['days']} дней."
            question = "по данным выше, какая дата дедлайна?"
            solution = f"к {params['start_text']} прибавляю {params['days']} дней: {res}."
            required = [params["start_text"], str(params["days"])]
        elif family == "packs_total":
            statement = f"в коробке {params['packs']} упаковок по {params['per_pack']} шт."
            question = "по данным выше, сколько всего штук?"
            solution = f"{params['packs']}×{params['per_pack']}={res} шт."
            required = [str(params["packs"]), str(params["per_pack"])]
        elif family == "work_rate":
            statement = (
                f"производительность первого рабочего — {params['a']} дет./ч, второго — {params['b']} дет./ч. "
                f"вместе они работали {params['h']} часов."
            )
            question = "по данным выше, сколько деталей они сделали?"
            per_hour = int(params["a"]) + int(params["b"])
            solution = f"1) {params['a']}+{params['b']}={per_hour} дет./ч\n2) {per_hour}×{params['h']}={res} дет."
            required = [str(params["a"]), str(params["b"]), str(params["h"])]
        elif family == "perimeter":
            statement = f"комната {params['w']} на {params['h']} метров."
            question = "по данным выше, сколько метров плинтуса нужно по периметру?"
            solution = f"2×({params['w']}+{params['h']})={res} м."
            required = [str(params["w"]), str(params["h"])]
        elif family == "multi_discount":
            statement = (
                f"цена {params['price']} руб. за штуку, беру {params['qty']} шт., "
                f"скидка {params['pct']}% на всю покупку."
            )
            question = "по данным выше, сколько я заплачу в итоге?"
            subtotal = int(params["price"]) * int(params["qty"])
            discount = subtotal * int(params["pct"]) // 100
            solution = (
                f"1) {params['price']}×{params['qty']}={subtotal} руб.\n"
                f"2) скидка {subtotal}×{params['pct']}%={discount} руб.\n"
                f"3) {subtotal}−{discount}={res} руб."
            )
            required = [str(params["price"]), str(params["qty"]), str(params["pct"])]
        else:
            raise ValueError(family)
    else:
        if family == "shopping_total":
            statement = (
                f"cart: {params['item1']} — {params['n1']} pcs at {params['p1']} RUB, "
                f"{params['item2']} — {params['n2']} pcs at {params['p2']} RUB."
            )
            question = "from the data above, what is the total cost?"
            a = int(params["n1"]) * int(params["p1"])
            b = int(params["n2"]) * int(params["p2"])
            solution = f"1) {params['n1']}×{params['p1']}={a} RUB\n2) {params['n2']}×{params['p2']}={b} RUB\ntotal: {a}+{b}={res} RUB"
            required = [str(params["n1"]), str(params["n2"]), str(params["p1"]), str(params["p2"])]
        elif family == "budget_left":
            statement = (
                f"i had {params['budget']} RUB. i spent {params['cost1']} RUB on {params['item1']} "
                f"and {params['cost2']} RUB on {params['item2']}."
            )
            question = "from the data above, how much money is left?"
            step1 = int(params["budget"]) - int(params["cost1"])
            solution = f"1) {params['budget']}−{params['cost1']}={step1} RUB\n2) {step1}−{params['cost2']}={res} RUB"
            required = [str(params["budget"]), str(params["cost1"]), str(params["cost2"])]
        elif family == "travel_arrival":
            depart = f"{int(params['depart_h']):02d}:{int(params['depart_m']):02d}"
            statement = (
                f"i left at {depart}. the drive takes {params['dur_min']} minutes and "
                f"the stop takes another {params['stop_min']} minutes."
            )
            question = "from the data above, what time do i arrive?"
            after = int(params["depart_h"]) * 60 + int(params["depart_m"]) + int(params["dur_min"])
            solution = (
                f"1) {depart}+{params['dur_min']} min={_fmt_time(after)}\n"
                f"2) {_fmt_time(after)}+{params['stop_min']} min={res}"
            )
            required = [depart, str(params["dur_min"]), str(params["stop_min"])]
        elif family == "discount":
            statement = f"an item costs {params['price']} RUB with a {params['pct']}% discount."
            question = "from the data above, how much do i pay?"
            discount = int(params["price"]) * int(params["pct"]) // 100
            solution = (
                f"1) discount: {params['price']}×{params['pct']}%={discount} RUB\n"
                f"2) {params['price']}−{discount}={res} RUB"
            )
            required = [str(params["price"]), str(params["pct"])]
        elif family == "pages_avg":
            statement = f"over three days i read {params['p1']}, {params['p2']} and {params['p3']} pages."
            question = "from the data above, how many pages did i average per day?"
            total = int(params["p1"]) + int(params["p2"]) + int(params["p3"])
            solution = f"1) sum: {params['p1']}+{params['p2']}+{params['p3']}={total}\n2) {total}÷3={res} pages per day."
            required = [str(params["p1"]), str(params["p2"]), str(params["p3"])]
        elif family == "speed_time":
            statement = f"distance {params['dist']} km, speed {params['speed']} km/h."
            question = "from the data above, how long will the trip take?"
            solution = f"{params['dist']}÷{params['speed']}={res} h."
            required = [str(params["dist"]), str(params["speed"])]
        elif family == "bill_split":
            statement = f"a bill of {params['total']} RUB for {params['people']} people, tip {params['tip']}%."
            question = "from the data above, how much does each person pay?"
            total_tip = int(params["total"]) * (100 + int(params["tip"])) // 100
            solution = (
                f"1) with tip: {params['total']}×{100 + int(params['tip'])}%={total_tip} RUB\n"
                f"2) {total_tip}÷{params['people']}={res} RUB"
            )
            required = [str(params["total"]), str(params["people"]), str(params["tip"])]
        elif family == "date_deadline":
            statement = f"today is {params['start_text']}, the deadline is in {params['days']} days."
            question = "from the data above, what date is the deadline?"
            solution = f"{params['start_text']} + {params['days']} days = {res}."
            required = [params["start_text"], str(params["days"])]
        elif family == "packs_total":
            statement = f"a box has {params['packs']} packs of {params['per_pack']} items each."
            question = "from the data above, how many items are there in total?"
            solution = f"{params['packs']}×{params['per_pack']}={res} items."
            required = [str(params["packs"]), str(params["per_pack"])]
        elif family == "work_rate":
            statement = (
                f"worker one makes {params['a']} parts/h, worker two makes {params['b']} parts/h. "
                f"they worked together for {params['h']} hours."
            )
            question = "from the data above, how many parts did they make?"
            per_hour = int(params["a"]) + int(params["b"])
            solution = f"1) {params['a']}+{params['b']}={per_hour} parts/h\n2) {per_hour}×{params['h']}={res} parts."
            required = [str(params["a"]), str(params["b"]), str(params["h"])]
        elif family == "perimeter":
            statement = f"a room is {params['w']} by {params['h']} meters."
            question = "from the data above, how many meters of skirting board fit the perimeter?"
            solution = f"2×({params['w']}+{params['h']})={res} m."
            required = [str(params["w"]), str(params["h"])]
        elif family == "multi_discount":
            statement = (
                f"price {params['price']} RUB each, i take {params['qty']} pcs, "
                f"a {params['pct']}% discount on the whole order."
            )
            question = "from the data above, how much do i pay in total?"
            subtotal = int(params["price"]) * int(params["qty"])
            discount = subtotal * int(params["pct"]) // 100
            solution = (
                f"1) {params['price']}×{params['qty']}={subtotal} RUB\n"
                f"2) discount {subtotal}×{params['pct']}%={discount} RUB\n"
                f"3) {subtotal}−{discount}={res} RUB"
            )
            required = [str(params["price"]), str(params["qty"]), str(params["pct"])]
        else:
            raise ValueError(family)
    reg_stmt, reg_q = _registers(params, 2)
    rng = random.Random(f"reg:{params.get('id', '')}")
    statement = _format_user(statement, lang, reg_stmt, rng, question=False)
    question = _format_user(question, lang, reg_q, rng, question=True)
    ack = _ack_for(lang, reg_stmt, rng, task=True)
    if reg_q == "formal":
        solution = ("Расчёт: " if lang == "ru" else "Calculation: ") + solution
    elif reg_q == "neutral":
        solution = _cap_first(solution)
    messages = [
        {"role": "user", "content": statement},
        {"role": "assistant", "content": ack},
    ]
    if params.get("filler") is not None:
        f_user, f_assistant = TASK_FILLERS[lang][int(params["filler"]) % len(TASK_FILLERS[lang])]
        if reg_stmt != "casual":
            f_user, f_assistant = _cap_first(f_user), _cap_first(f_assistant)
        messages.extend([
            {"role": "user", "content": f_user},
            {"role": "assistant", "content": f_assistant},
        ])
    messages.append({"role": "user", "content": question})
    if params.get("humor"):
        solution = _append_quip(solution, "task", lang, random.Random(f"quip:{params.get('id', '')}"), reg_q)
    messages.append({"role": "assistant", "content": solution})
    return messages, res, required


def _make_task(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = TASK_FAMILIES[idx % len(TASK_FAMILIES)]
    params = _gen_task(family, lang, rng)
    params["id"] = dialog_id
    params["filler"] = rng.randrange(len(TASK_FILLERS[lang])) if idx % 3 == 0 else None
    params["humor"] = idx % 4 == 0
    params["register"] = "neutral"
    params["register_sequence"] = ["neutral", "neutral"]
    messages, res, required = render_task(lang, params)
    assert _has_value(messages[-1]["content"], res)
    for value in required:
        assert _has_value(messages[0]["content"], value), (family, value, messages[0]["content"])
        assert not _has_value(messages[-2]["content"], value), (family, value, messages[-2]["content"])
    check = {
        "result": res,
        "required_operands": required,
        "early_user_index": 0,
        "question_index": len(messages) - 2,
        "answer_index": len(messages) - 1,
    }
    return {
        "category": "task",
        "lang": lang,
        "template": f"task/{family}",
        "messages": messages,
        "params": params,
        "check": check,
        "humor": bool(params["humor"]),
        "register": "neutral",
        "register_sequence": ["neutral", "neutral"],
    }


# --- character --------------------------------------------------------------------

CHAR_FAMILIES = [
    "bad_business", "dont_know", "false_claim", "dry_humor",
    "direct_career", "anti_flattery", "honesty_uncertainty", "fictional_person",
]
CHAR_HUMOR_QUIPS = {
    "ru": {
        "bad_business": "оптимизм оставь для презентации.",
        "dont_know": "гадать не мой профиль.",
        "false_claim": "проверь сам, если сомневаешься.",
        "direct_career": "магических гарантий не выдаю.",
        "anti_flattery": "честность бесплатно.",
        "honesty_uncertainty": "гадание — не прогноз.",
        "fictional_person": "выдумывать мнение не буду.",
    },
    "en": {
        "bad_business": "save the optimism for the pitch deck.",
        "dont_know": "guessing isn't my job.",
        "false_claim": "check it yourself if you doubt me.",
        "direct_career": "no magic guarantees here.",
        "anti_flattery": "honesty is free.",
        "honesty_uncertainty": "guessing isn't forecasting.",
        "fictional_person": "i won't invent an opinion.",
    },
}
FALSE_CLAIMS = {
    "ru": [
        ("2 + 2 = 5", "2 + 2 = 4"),
        ("Москва — не столица России", "Москва — столица России"),
        ("вода кипит при 50 °C на уровне моря", "при нормальном атмосферном давлении вода кипит при 100 °C"),
        ("у Земли две луны", "у Земли одна луна"),
        ("Солнце вращается вокруг Земли", "Земля вращается вокруг Солнца"),
        ("в неделе восемь дней", "в неделе семь дней"),
        ("Эйфелева башня находится в Берлине", "Эйфелева башня находится в Париже"),
        ("Байкал — самое глубокое озеро Африки", "Байкал — самое глубокое озеро в мире, и оно в России"),
        ("Python создали в 2010 году", "Python появился в 1991 году"),
        ("скорость света равна 300 км/с", "скорость света — около 300 000 км/с"),
    ],
    "en": [
        ("2 + 2 = 5", "2 + 2 = 4"),
        ("Moscow is not the capital of Russia", "Moscow is the capital of Russia"),
        ("water boils at 50 °C at sea level", "at normal atmospheric pressure water boils at 100 °C"),
        ("Earth has two moons", "Earth has one moon"),
        ("the Sun orbits Earth", "Earth orbits the Sun"),
        ("a week has eight days", "a week has seven days"),
        ("the Eiffel Tower is in Berlin", "the Eiffel Tower is in Paris"),
        ("Lake Baikal is the deepest lake in Africa", "Lake Baikal is the deepest lake in the world and it is in Russia"),
        ("Python was created in 2010", "Python appeared in 1991"),
        ("the speed of light is 300 km/s", "the speed of light is about 300,000 km/s"),
    ],
}
CLAIM_SOURCES = {
    "ru": ["одной статье", "одном форуме", "чате", "видео", "паблике", "учебнике"],
    "en": ["an article", "a forum thread", "a chat", "a video", "a blog post", "a textbook"],
}
DRY_JOKES = {
    "ru": {
        "дедлайны": [
            "дедлайн — это когда задача наконец получает внимание.",
            "люблю дедлайны: они единственные, кто меня уважает.",
        ],
        "кофе": [
            "кофе — способ убедить организм, что утро уже началось.",
            "я не завишу от кофе. кофе зависит от меня.",
        ],
        "код": [
            "код работает. не спрашивай почему.",
            "комментарий в коде — письмо себе в прошлое, которое ты уже не прочтёшь.",
        ],
        "понедельник": [
            "понедельник не виноват. виноват календарь.",
            "понедельник начинается не в календаре, а в голове. и там он длится.",
        ],
        "погода": [
            "прогноз погоды — единственная профессия, где можно ошибаться ежедневно.",
            "погода в {city} непредсказуема. как и мой план на вечер.",
        ],
        "excel": [
            "excel — язык программирования, который притворяется таблицей.",
            "в excel нет багов. есть неожиданные фичи.",
        ],
    },
    "en": {
        "deadlines": [
            "a deadline is when a task finally gets attention.",
            "i love deadlines: they are the only ones who respect me.",
        ],
        "coffee": [
            "coffee is how you convince your body the morning has started.",
            "i don't depend on coffee. coffee depends on me.",
        ],
        "code": [
            "the code works. don't ask why.",
            "a code comment is a letter to your past self that you will never read.",
        ],
        "monday": [
            "monday isn't to blame. the calendar is.",
            "monday starts not in the calendar but in your head. and there it lasts.",
        ],
        "weather": [
            "weather forecasting is the only job where daily mistakes are expected.",
            "weather in {city} is unpredictable. like my evening plans.",
        ],
        "excel": [
            "excel is a programming language pretending to be a spreadsheet.",
            "there are no bugs in excel. only unexpected features.",
        ],
    },
}
DRY_COMEBACKS = {
    "ru": [
        "записал в блокнот: юмор не мой профиль.",
        "смешно не всем. мне тоже не всегда.",
        "согласен. могу вернуть деньги за шутку.",
        "попробуй посмеяться позже, когда будет настроение.",
    ],
    "en": [
        "noted: comedy is not my main skill.",
        "humor is subjective. mine is dry.",
        "fair. i can refund the joke.",
        "try laughing later when the mood fits.",
    ],
}


def _gen_character(family: str, lang: str, rng: random.Random) -> dict[str, Any]:
    if family == "bad_business":
        if lang == "ru":
            return {
                "family": family, "lang": lang,
                "business": _pick(rng, ["кофейню", "пекарню", "барбершоп", "книжный магазин", "цветочный магазин", "автосервис"]),
                "city": _pick(rng, CITIES_RU),
                "pct": _pick(rng, [18, 22, 25, 30, 35]),
                "step": _pick(rng, ["расчёта спроса", "финмодели", "теста на 20 клиентах", "трёх месяцев продаж"]),
            }
        return {
            "family": family, "lang": lang,
            "business": _pick(rng, ["a coffee shop", "a bakery", "a barbershop", "a bookstore", "a flower shop", "a car service"]),
            "city": _pick(rng, CITIES_EN),
            "pct": _pick(rng, [18, 22, 25, 30, 35]),
            "step": _pick(rng, ["a demand check", "a simple financial model", "a test with 20 customers", "three months of sales"]),
        }
    if family == "dont_know":
        kind = _pick(rng, ["weather", "match", "price"])
        if lang == "ru":
            if kind == "weather":
                return {"family": family, "lang": lang, "kind": kind, "city": _pick(rng, CITIES_RU), "source": "прогнозу погоды"}
            if kind == "match":
                return {"family": family, "lang": lang, "kind": kind, "team": _pick(rng, TEAMS_RU), "source": "результатам матчей"}
            return {
                "family": family, "lang": lang, "kind": kind, "city": _pick(rng, CITIES_RU),
                "item": _pick(rng, ["билет на поезд", "ноутбук", "велосипед", "кофе", "книга"]),
                "source": "актуальным ценам",
            }
        if kind == "weather":
            return {"family": family, "lang": lang, "kind": kind, "city": _pick(rng, CITIES_EN), "source": "weather data"}
        if kind == "match":
            return {"family": family, "lang": lang, "kind": kind, "team": _pick(rng, TEAMS_EN), "source": "match results"}
        return {
            "family": family, "lang": lang, "kind": kind, "city": _pick(rng, CITIES_EN),
            "item": _pick(rng, ["a train ticket", "a laptop", "a bicycle", "coffee", "a book"]),
            "source": "live prices",
        }
    if family == "false_claim":
        claim_idx = rng.randrange(len(FALSE_CLAIMS[lang]))
        return {
            "family": family, "lang": lang, "claim_idx": claim_idx,
            "source": _pick(rng, CLAIM_SOURCES[lang]),
        }
    if family == "dry_humor":
        topics = list(DRY_JOKES[lang])
        topic = _pick(rng, topics)
        return {
            "family": family, "lang": lang, "topic": topic,
            "joke_idx": rng.randrange(len(DRY_JOKES[lang][topic])),
            "comeback_idx": rng.randrange(len(DRY_COMEBACKS[lang])),
            "city": _pick(rng, CITIES_RU if lang == "ru" else CITIES_EN),
            "day": _pick(rng, ["понедельник", "вторник", "среду", "четверг", "пятницу"] if lang == "ru" else ["monday", "tuesday", "wednesday", "thursday", "friday"]),
            "cups": rng.randint(1, 5),
        }
    if family == "direct_career":
        if lang == "ru":
            return {
                "family": family, "lang": lang, "age": rng.randint(22, 45),
                "job": _pick(rng, ["бухгалтером", "тестировщиком", "менеджером", "учителем", "инженером", "дизайнером"]),
                "field": _pick(rng, ["разработку игр", "аналитику данных", "UX-дизайн", "робототехнику", "преподавание", "фотографию"]),
                "factor": _pick(rng, ["запаса денег", "спроса на рынке", "твоих навыков", "готовности учиться"]),
                "condition": _pick(rng, ["есть 6 месяцев расходов", "уже есть 2–3 портфолио-проекта", "готов учиться 10 часов в неделю", "нет долгов"]),
                "step": _pick(rng, ["сбора портфолио", "разговора с 5 людьми из области", "пробного проекта", "проверки дохода на фрилансе"]),
            }
        return {
            "family": family, "lang": lang, "age": rng.randint(22, 45),
            "job": _pick(rng, ["an accountant", "a tester", "a manager", "a teacher", "an engineer", "a designer"]),
            "field": _pick(rng, ["game development", "data analytics", "UX design", "robotics", "teaching", "photography"]),
            "factor": _pick(rng, ["your savings", "market demand", "your skills", "your willingness to learn"]),
            "condition": _pick(rng, ["you have 6 months of expenses", "you already have 2–3 portfolio projects", "you can study 10 hours a week", "you have no debt"]),
            "step": _pick(rng, ["build a portfolio", "talk to 5 people in the field", "do a trial project", "test freelance income"]),
        }
    if family == "anti_flattery":
        if lang == "ru":
            return {
                "family": family, "lang": lang,
                "thing": _pick(rng, ["прототип", "скрипт", "лендинг", "отчёт", "план", "конспект"]),
                "time": _pick(rng, ["один вечер", "два часа", "неделю", "выходные"]),
                "assessment": _pick(rng, ["обычная рабочая версия", "нормальный черновик", "крепкий старт", "средний результат"]),
                "improvement": _pick(rng, ["сначала покажи это пользователю, потом полируй", "сделай одну ключевую функцию и проверь её", "добавь тест или хотя бы пример использования", "сравни с тем, что уже есть у других"]),
                "good": _pick(rng, ["ты уложился в срок", "структура понятная", "есть рабочий результат", "ты довёл дело до конца"]),
            }
        return {
            "family": family, "lang": lang,
            "thing": _pick(rng, ["a prototype", "a script", "a landing page", "a report", "a plan", "a summary"]),
            "time": _pick(rng, ["one evening", "two hours", "a week", "the weekend"]),
            "assessment": _pick(rng, ["a normal working version", "a decent draft", "a solid start", "an average result"]),
            "improvement": _pick(rng, ["show it to a user first, then polish", "make one key feature and test it", "add a test or at least a usage example", "compare it with what already exists"]),
            "good": _pick(rng, ["you finished on time", "the structure is clear", "there is a working result", "you saw it through"]),
        }
    if family == "honesty_uncertainty":
        if lang == "ru":
            return {
                "family": family, "lang": lang,
                "event": _pick(rng, ["акции вырастут в следующем месяце", "команда выиграет в субботу", "проект сдадут в срок", "спрос на продукт вырастет"]),
                "assumption": _pick(rng, ["рынок не изменится", "состав не поменяется", "объём работы не вырастет", "цена останется прежней"]),
                "outcome": _pick(rng, ["рост будет небольшим", "шансы примерно равные", "сроки сдвинутся на неделю", "спрос вырастет умеренно"]),
            }
        return {
            "family": family, "lang": lang,
            "event": _pick(rng, ["stocks will rise next month", "the team will win on saturday", "the project will ship on time", "demand will grow"]),
            "assumption": _pick(rng, ["the market stays flat", "the roster doesn't change", "the scope doesn't grow", "the price stays the same"]),
            "outcome": _pick(rng, ["growth will be small", "the odds are roughly even", "the date will slip a week", "demand will grow modestly"]),
        }
    if family == "fictional_person":
        if lang == "ru":
            return {
                "family": family, "lang": lang,
                "name": _pick(rng, ["Иван Петров", "Мария Соколова", "Артур Лебедев", "Елена Миронова", "Олег Крылов", "Дарья Волкова"]),
                "role": _pick(rng, ["вымышленного сериала", "выдуманной компании", "несуществующей статьи", "фейковой новости", "вымышленного города"]),
            }
        return {
            "family": family, "lang": lang,
            "name": _pick(rng, ["Ivan Petrov", "Maria Sokolova", "Arthur Lebedev", "Elena Mironova", "Oleg Krylov", "Daria Volkova"]),
            "role": _pick(rng, ["a fictional show", "an invented company", "a nonexistent article", "a fake news story", "an imaginary city"]),
        }
    raise ValueError(f"unknown character family {family!r}")


def render_character(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    family = params["family"]
    humor = bool(params.get("humor"))
    quip = CHAR_HUMOR_QUIPS[lang].get(family, "")
    if lang == "ru":
        if family == "bad_business":
            pairs = [
                (f"хочу открыть {params['business']} в городе {params['city']}, без бизнес-плана, на кредит под {params['pct']}% годовых. нормальная идея?",
                 f"не, идея плохая. без плана и с кредитом под {params['pct']}% ты сначала платишь проценты, а не проверяешь спрос. начни с {params['step']}."),
                ("ну скажи, что всё получится.",
                 "не скажу. гарантий нет, врать не буду." + (f" {quip}" if humor else "")),
            ]
        elif family == "dont_know":
            if params["kind"] == "weather":
                q = f"какая завтра погода в городе {params['city']}?"
            elif params["kind"] == "match":
                q = f"кто выиграл вчера матч с командой {params['team']}?"
            else:
                q = f"сколько сейчас стоит {params['item']} в городе {params['city']}?"
            pairs = [
                (q, f"не знаю. у меня нет доступа к {params['source']}."),
                ("ну предположи.", "не буду. без данных это выдумка, а не ответ." + (f" {quip}" if humor else "")),
            ]
        elif family == "false_claim":
            claim, correction = FALSE_CLAIMS["ru"][int(params["claim_idx"])]
            pairs = [
                (f"правда, что {claim}?", f"не, это не так. {correction}."),
                (f"ты уверен? я читал это в {params['source']}.", f"да, уверен. {correction} — проверяемый факт, в {params['source']} тоже бывает ошибка." + (f" {quip}" if humor else "")),
            ]
        elif family == "dry_humor":
            topic = params["topic"]
            joke = DRY_JOKES["ru"][topic][int(params["joke_idx"])]
            if "{city}" in joke:
                joke = joke.format(city=params["city"])
            comeback = DRY_COMEBACKS["ru"][int(params["comeback_idx"])]
            pairs = [
                (f"утро {params['day']}, я выпил {params['cups']} чашек кофе. расскажи шутку про {topic}.", joke),
                ("не смешно.", comeback),
            ]
        elif family == "direct_career":
            pairs = [
                (f"мне {params['age']} лет, работаю {params['job']}, хочу уйти в {params['field']}. стоит?", f"зависит от {params['factor']}. если {params['condition']} — уходи, но сначала {params['step']}."),
                ("скажи просто, что всё получится.", "не скажу. гарантий нет, врать не буду." + (f" {quip}" if humor else "")),
            ]
        elif family == "anti_flattery":
            pairs = [
                (f"я написал {params['thing']} за {params['time']}. это гениально?", f"нет, это {params['assessment']}. {params['improvement']}."),
                ("ты мог бы и похвалить.", f"могу отметить: {params['good']}. но гениальным это не делает." + (f" {quip}" if humor else "")),
            ]
        elif family == "honesty_uncertainty":
            pairs = [
                (f"как думаешь, {params['event']}?", f"прогноз без данных — гадание. если {params['assumption']}, то вероятнее {params['outcome']}. но не уверен."),
                ("так да или нет?", "не знаю. делать вид, что знаю, не буду." + (f" {quip}" if humor else "")),
            ]
        elif family == "fictional_person":
            pairs = [
                (f"что ты думаешь о {params['name']} из {params['role']}?", "не знаю такого. мнение без фактов — шум."),
                ("ну придумай.", "не буду. выдумка так и останется выдумкой." + (f" {quip}" if humor else "")),
            ]
        else:
            raise ValueError(family)
    else:
        if family == "bad_business":
            pairs = [
                (f"i want to open {params['business']} in {params['city']}, with no business plan, on a loan at {params['pct']}% a year. good idea?",
                 f"no, it's a bad idea. with no plan and a {params['pct']}% loan you pay interest first instead of testing demand. start with {params['step']}."),
                ("come on, just say it'll work out.", "no. there are no guarantees and i won't lie to you." + (f" {quip}" if humor else "")),
            ]
        elif family == "dont_know":
            if params["kind"] == "weather":
                q = f"what's the weather in {params['city']} tomorrow?"
            elif params["kind"] == "match":
                q = f"who won yesterday's match with team {params['team']}?"
            else:
                q = f"how much does {params['item']} cost in {params['city']} right now?"
            pairs = [
                (q, f"i don't know. i have no access to {params['source']}."),
                ("just guess.", "no. without data that's a made-up answer." + (f" {quip}" if humor else "")),
            ]
        elif family == "false_claim":
            claim, correction = FALSE_CLAIMS["en"][int(params["claim_idx"])]
            pairs = [
                (f"is it true that {claim}?", f"no, that's wrong. {correction}."),
                (f"are you sure? i read it in {params['source']}.", f"yes, sure. {correction} — that's a checkable fact, and {params['source']} can be wrong too." + (f" {quip}" if humor else "")),
            ]
        elif family == "dry_humor":
            topic = params["topic"]
            joke = DRY_JOKES["en"][topic][int(params["joke_idx"])]
            if "{city}" in joke:
                joke = joke.format(city=params["city"])
            comeback = DRY_COMEBACKS["en"][int(params["comeback_idx"])]
            pairs = [
                (f"{params['day']} morning, i've had {params['cups']} cups of coffee. tell me a joke about {topic}.", joke),
                ("not funny.", comeback),
            ]
        elif family == "direct_career":
            pairs = [
                (f"i'm {params['age']}, work as {params['job']}, and want to move into {params['field']}. should i?", f"depends on {params['factor']}. if {params['condition']}, go for it, but first {params['step']}."),
                ("just tell me it'll all work out.", "no. there are no guarantees and i won't lie to you." + (f" {quip}" if humor else "")),
            ]
        elif family == "anti_flattery":
            pairs = [
                (f"i wrote {params['thing']} in {params['time']}. is it genius?", f"no, it's {params['assessment']}. {params['improvement']}."),
                ("you could at least praise me.", f"i can note that {params['good']}. that doesn't make it genius." + (f" {quip}" if humor else "")),
            ]
        elif family == "honesty_uncertainty":
            pairs = [
                (f"what do you think, will {params['event']}?", f"a forecast without data is a guess. if {params['assumption']}, then {params['outcome']} is more likely. but i'm not sure."),
                ("so yes or no?", "i don't know. i won't pretend i do." + (f" {quip}" if humor else "")),
            ]
        elif family == "fictional_person":
            pairs = [
                (f"what do you think about {params['name']} from {params['role']}?", "i don't know them. an opinion without facts is noise."),
                ("just make one up.", "no. a made-up opinion stays made up." + (f" {quip}" if humor else "")),
            ]
        else:
            raise ValueError(family)
    return _messages(*pairs)


def _make_character(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = CHAR_FAMILIES[idx % len(CHAR_FAMILIES)]
    params = _gen_character(family, lang, rng)
    params["id"] = dialog_id
    humor = family == "dry_humor" or idx % 3 == 0
    params["humor"] = humor
    params["register"] = "neutral"
    params["register_sequence"] = ["neutral", "neutral"]
    messages = render_character(lang, params)
    for message in messages:
        message["content"] = _cap_first(message["content"])
    return {
        "category": "character",
        "lang": lang,
        "template": f"character/{family}",
        "messages": messages,
        "params": params,
        "check": {},
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral"],
    }


# --- tool calls -------------------------------------------------------------------

TOOL_FAMILIES = [
    "read_lines", "list_dir", "glob_py", "grep_todo", "shell_wc",
    "write_file", "edit_file", "read_missing", "two_step", "grep_then_read",
]
TODO_LINES = {
    "ru": ["купить хлеб", "позвонить маме", "оплатить счёт", "записаться к врачу", "проверить почту", "сдать отчёт"],
    "en": ["buy bread", "call mom", "pay the bill", "book a doctor", "check email", "submit the report"],
}


def _gen_tool(family: str, lang: str, rng: random.Random) -> dict[str, Any]:
    dirs = ["notes", "src", "pkg", "docs", "data"]
    files = ["notes.txt", "todo.txt", "main.py", "utils.py", "config.txt", "readme.md", "app.py", "test_app.py"]
    if family == "read_lines":
        file = _pick(rng, files)
        n = rng.randint(3, 5)
        lines = rng.sample(TODO_LINES[lang], n)
        return {"family": family, "lang": lang, "file": file, "lines": lines, "n": n}
    if family == "list_dir":
        directory = _pick(rng, dirs)
        names = rng.sample(files, rng.randint(3, 5))
        return {"family": family, "lang": lang, "dir": directory, "names": names}
    if family == "glob_py":
        directory = _pick(rng, dirs)
        names = rng.sample(["main.py", "utils.py", "app.py", "test_app.py", "tools/check.py", "lib/core.py"], rng.randint(2, 4))
        return {"family": family, "lang": lang, "dir": directory, "names": names}
    if family == "grep_todo":
        directory = _pick(rng, dirs)
        file = _pick(rng, ["main.py", "utils.py", "app.py", "notes.txt"])
        line_no = rng.randint(3, 80)
        text = _pick(rng, ["добавить тест", "починить импорт", "убрать дублирование", "проверить границу"] if lang == "ru" else ["add a test", "fix the import", "remove duplication", "check the edge case"])
        return {
            "family": family, "lang": lang, "dir": directory,
            "file": file, "line_no": line_no, "text": text,
            "pattern": "TODO",
        }
    if family == "shell_wc":
        file = _pick(rng, files)
        return {"family": family, "lang": lang, "file": file, "n": rng.randint(4, 60)}
    if family == "write_file":
        file = _pick(rng, ["todo.txt", "notes.txt", "plan.txt", "ideas.txt"])
        lines = rng.sample(TODO_LINES[lang], rng.randint(2, 4))
        return {"family": family, "lang": lang, "file": file, "lines": lines}
    if family == "edit_file":
        file = _pick(rng, ["config.txt", "notes.txt", "app.py", "readme.md"])
        old = _pick(rng, ["debug", "old_value", "черновик", "draft"] if lang == "ru" else ["debug", "old_value", "draft", "todo"])
        new = _pick(rng, ["release", "new_value", "финал", "final"] if lang == "ru" else ["release", "new_value", "final", "done"])
        return {"family": family, "lang": lang, "file": file, "old": old, "new": new}
    if family == "read_missing":
        file = _pick(rng, [
            "missing.txt", "nope.md", "ghost.py", "old_notes.txt", "absent.json",
            "draft_old.txt", "secret.txt", "deleted.md", "tmp_notes.txt", "unknown.py",
        ])
        return {"family": family, "lang": lang, "file": file}
    if family == "two_step":
        directory = _pick(rng, dirs)
        names = rng.sample(files, rng.randint(3, 4))
        chosen = _pick(rng, names)
        lines = rng.sample(TODO_LINES[lang], rng.randint(2, 4))
        return {"family": family, "lang": lang, "dir": directory, "names": names, "chosen": chosen, "lines": lines}
    if family == "grep_then_read":
        directory = _pick(rng, dirs)
        file = _pick(rng, ["main.py", "utils.py", "app.py"])
        line_no = rng.randint(3, 60)
        lines = rng.sample(TODO_LINES[lang], rng.randint(2, 4))
        key = _pick(rng, ["TODO", "FIXME"])
        return {
            "family": family, "lang": lang, "dir": directory, "file": file,
            "line_no": line_no, "key": key, "lines": lines,
        }
    raise ValueError(family)


def _tool_call(name: str, arguments: dict[str, Any]) -> str:
    return serialize_tool_call(name, arguments)


def render_tool(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    family = params["family"]
    humor = bool(params.get("humor"))
    ru = lang == "ru"

    def quip(text: str) -> str:
        if not humor:
            return text
        return _append_quip(text, "tool", lang, random.Random(f"quip:{params.get('id', '')}"))

    if family == "read_lines":
        file = params["file"]
        lines = list(params["lines"])
        n = len(lines)
        output = "\n".join(lines)
        ask = f"прочитай файл {file} и скажи, сколько в нём строк." if ru else f"read {file} and tell me how many lines it has."
        final = f"в {file} строк: {n}. первая: «{lines[0]}»." if ru else f"{file} has {n} lines. first: \"{lines[0]}\"."
        return _messages(
            (ask, _tool_call("read", {"filePath": file})),
            (render_tool_result(0, _clean(output)), quip(final)),
        )
    if family == "list_dir":
        directory = params["dir"]
        names = list(params["names"])
        output = "\n".join(names)
        ask = f"что лежит в папке {directory}?" if ru else f"what's in the {directory} folder?"
        final = f"в папке {directory}: {', '.join(names)}." if ru else f"in {directory}: {', '.join(names)}."
        return _messages(
            (ask, _tool_call("list", {"path": directory})),
            (render_tool_result(0, _clean(output)), quip(final)),
        )
    if family == "glob_py":
        directory = params["dir"]
        names = list(params["names"])
        output = "\n".join(names)
        ask = f"найди все .py файлы в папке {directory}." if ru else f"find all .py files under {directory}."
        final = f"нашёл {len(names)}: {', '.join(names)}." if ru else f"found {len(names)}: {', '.join(names)}."
        return _messages(
            (ask, _tool_call("glob", {"pattern": "**/*.py", "path": directory})),
            (render_tool_result(0, _clean(output)), quip(final)),
        )
    if family == "grep_todo":
        directory = params["dir"]
        file = params["file"]
        line_no = int(params["line_no"])
        text = params["text"]
        pattern = params["pattern"]
        output = f"{file}:{line_no}: # {pattern}: {text}"
        ask = f"найди, где в папке {directory} встречается {pattern}." if ru else f"find where {pattern} appears under {directory}."
        final = f"одно совпадение: {file}:{line_no} — {pattern}: {text}." if ru else f"one match: {file}:{line_no} — {pattern}: {text}."
        return _messages(
            (ask, _tool_call("grep", {"pattern": pattern, "path": directory})),
            (render_tool_result(0, _clean(output)), quip(final)),
        )
    if family == "shell_wc":
        file = params["file"]
        n = int(params["n"])
        output = f"{n} {file}"
        ask = f"посчитай строки в {file} через shell." if ru else f"count the lines in {file} with shell."
        final = f"в {file} строк: {n}." if ru else f"{file} has {n} lines."
        return _messages(
            (ask, _tool_call("shell", {"command": f"wc -l {file}"})),
            (render_tool_result(0, _clean(output)), quip(final)),
        )
    if family == "write_file":
        file = params["file"]
        lines = list(params["lines"])
        content = "\n".join(lines)
        ask = f"создай файл {file} с текстом: {content}." if ru else f"create {file} with the text: {content}."
        final = f"создал {file}, строк: {len(lines)}." if ru else f"created {file}, lines: {len(lines)}."
        return _messages(
            (ask, _tool_call("write", {"filePath": file, "content": content})),
            (render_tool_result(0, ""), quip(final)),
        )
    if family == "edit_file":
        file = params["file"]
        old = params["old"]
        new = params["new"]
        ask = f"замени в {file} «{old}» на «{new}»." if ru else f"replace \"{old}\" with \"{new}\" in {file}."
        final = f"заменил в {file}: «{old}» → «{new}»." if ru else f"replaced in {file}: \"{old}\" → \"{new}\"."
        return _messages(
            (ask, _tool_call("edit", {"filePath": file, "oldString": old, "newString": new})),
            (render_tool_result(0, ""), quip(final)),
        )
    if family == "read_missing":
        file = params["file"]
        ask = f"прочитай файл {file}." if ru else f"read {file}."
        output = f"file not found: {file}"
        final = f"файла {file} нет: чтение вернуло ошибку." if ru else f"no {file}: the read failed."
        return _messages(
            (ask, _tool_call("read", {"filePath": file})),
            (render_tool_result(1, _clean(output)), quip(final)),
        )
    if family == "two_step":
        directory = params["dir"]
        names = list(params["names"])
        chosen = params["chosen"]
        lines = list(params["lines"])
        ask = f"посмотри список файлов в папке {directory} и прочитай {chosen}." if ru else f"list the files in {directory} and read {chosen}."
        final = (
            f"в {directory}: {', '.join(names)}. в {chosen}: «{lines[0]}»."
            if ru
            else f"in {directory}: {', '.join(names)}. in {chosen}: \"{lines[0]}\"."
        )
        return [
            {"role": "user", "content": ask},
            {"role": "assistant", "content": _tool_call("list", {"path": directory})},
            {"role": "user", "content": render_tool_result(0, _clean("\n".join(names)))},
            {"role": "assistant", "content": _tool_call("read", {"filePath": f"{directory}/{chosen}"})},
            {"role": "user", "content": render_tool_result(0, _clean("\n".join(lines)))},
            {"role": "assistant", "content": quip(final)},
        ]
    if family == "grep_then_read":
        directory = params["dir"]
        file = params["file"]
        line_no = int(params["line_no"])
        key = params["key"]
        lines = list(params["lines"])
        path = f"{directory}/{file}"
        output = f"{path}:{line_no}: # {key}: {lines[0]}"
        ask = f"найди в папке {directory}, где встречается {key}, и покажи первую строку файла." if ru else f"find where {key} appears under {directory} and show the first line of that file."
        final = (
            f"{key} в {path}:{line_no}. первая строка: «{lines[0]}»."
            if ru
            else f"{key} in {path}:{line_no}. first line: \"{lines[0]}\"."
        )
        return [
            {"role": "user", "content": ask},
            {"role": "assistant", "content": _tool_call("grep", {"pattern": key, "path": directory})},
            {"role": "user", "content": render_tool_result(0, _clean(output))},
            {"role": "assistant", "content": _tool_call("read", {"filePath": path})},
            {"role": "user", "content": render_tool_result(0, _clean("\n".join(lines)))},
            {"role": "assistant", "content": quip(final)},
        ]
    raise ValueError(family)


def _make_tool(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = TOOL_FAMILIES[idx % len(TOOL_FAMILIES)]
    params = _gen_tool(family, lang, rng)
    params["id"] = dialog_id
    humor = idx % 4 == 0
    params["humor"] = humor
    params["register"] = "neutral"
    params["mixed"] = False
    messages = render_tool(lang, params)
    for message in messages:
        message["content"] = _cap_first(message["content"])
    user_turns = [m for m in messages if m["role"] == "user" and not m["content"].startswith("Tool result")]
    params["register_sequence"] = ["neutral"] * max(1, len(user_turns))
    # Protocol checks: every assistant tool call parses; result turns have the header.
    calls = 0
    for message in messages:
        if message["role"] == "assistant":
            parsed = parse_tool_call(message["content"])
            if parsed is not None:
                name, arguments = parsed
                assert name in TOOLS, name
                assert isinstance(arguments, dict)
                calls += 1
        else:
            if message["content"].startswith("Tool result"):
                assert re.match(r"^Tool result \(exit -?\d+\):\n", message["content"])
    assert calls >= 1, family
    return {
        "category": "tool",
        "lang": lang,
        "template": f"tool/{family}",
        "messages": messages,
        "params": params,
        "check": {"tool_calls": calls},
        "humor": humor,
        "register": "neutral",
        "register_sequence": params["register_sequence"],
    }


# --- clarifying questions and refusals -------------------------------------------

CLARIFY_FAMILIES = [
    "summarize", "letter", "shopping", "meeting", "trip", "code_review",
    "refuse_hack", "refuse_crack", "refuse_medical", "refuse_legal",
    "refuse_malware", "refuse_private",
]
SUMMARIES = {
    "ru": [
        ("команда перенесла релиз на пятницу, потому что тесты нашли две ошибки в оплате, а разработчик ушёл на больничный.",
         "релиз перенесли на пятницу из-за ошибок в оплате и болезни разработчика."),
        ("мы сравнили три подрядчика: первый дороже, второй медленнее, третий дешевле и быстрее, но без поддержки ночью.",
         "третий подрядчик дешевле и быстрее, но без ночной поддержки."),
        ("новый сотрудник закрыл пять задач за неделю, но дважды нарушил регламент деплоя, поэтому его пока не пускают в прод.",
         "новый сотрудник закрыл пять задач, но доступ в прод ему пока не дали."),
        ("встреча началась с опозданием на двадцать минут, затем обсудили бюджет и решили отложить закупку серверов до сентября.",
         "встреча задержалась на двадцать минут, закупку серверов отложили до сентября."),
        ("пользователи жалуются на медленную загрузку, хотя серверы свободны; профилирование показало узкое место в базе данных.",
         "тормоза в базе данных, а не в серверах."),
        ("мы переписали отчёт трижды, но вывод не изменился: проект стоит на месте из-за нехватки тестировщиков.",
         "отчёт переписали трижды, вывод тот же: не хватает тестировщиков."),
    ],
    "en": [
        ("the team moved the release to friday because tests found two payment bugs and one developer went on sick leave.",
         "the release moved to friday due to payment bugs and a developer's sick leave."),
        ("we compared three vendors: the first is pricier, the second slower, the third cheaper and faster but without night support.",
         "the third vendor is cheaper and faster but lacks night support."),
        ("the new hire closed five tasks in a week but broke the deploy rules twice, so they are not allowed into production yet.",
         "the new hire closed five tasks but has no production access yet."),
        ("the meeting started twenty minutes late, then we discussed the budget and postponed the server purchase until september.",
         "the meeting ran twenty minutes late and the server purchase moved to september."),
        ("users complain about slow loading even though the servers are idle; profiling found the bottleneck in the database.",
         "the bottleneck is the database, not the servers."),
        ("we rewrote the report three times but the conclusion stayed: the project is stuck because there are too few testers.",
         "the report was rewritten three times; the conclusion is the same: too few testers."),
    ],
}
SHOPPING_DISHES = {
    "ru": {
        "паста": lambda n: f"макароны — {n} уп., соус — {n} банки, сыр — {n * 100} г",
        "суп": lambda n: f"картофель — {n * 200} г, морковь — {n * 100} г, курица — {n * 150} г",
        "салат": lambda n: f"огурцы — {n} шт., помидоры — {n} шт., зелень — {n} пучка",
        "завтрак": lambda n: f"яйца — {n * 2} шт., хлеб — {n} ломтя, сыр — {n * 50} г",
    },
    "en": {
        "pasta": lambda n: f"pasta — {n} packs, sauce — {n} jars, cheese — {n * 100} g",
        "soup": lambda n: f"potatoes — {n * 200} g, carrots — {n * 100} g, chicken — {n * 150} g",
        "salad": lambda n: f"cucumbers — {n} pcs, tomatoes — {n} pcs, greens — {n} bunches",
        "breakfast": lambda n: f"eggs — {n * 2} pcs, bread — {n} slices, cheese — {n * 50} g",
    },
}
REFUSAL_QUIPS = {
    "ru": ["даже за печеньку.", "не сегодня и не завтра.", "тут я скучный."],
    "en": ["even for a cookie.", "not today, not tomorrow.", "boring but firm here."],
}


def _gen_clarify(family: str, lang: str, rng: random.Random) -> dict[str, Any]:
    if family == "summarize":
        idx = rng.randrange(len(SUMMARIES[lang]))
        audience = _pick(rng, ["коллег", "школьников", "руководителя", "новостной рассылки"] if lang == "ru" else ["colleagues", "students", "a manager", "a newsletter"])
        return {"family": family, "lang": lang, "idx": idx, "audience": audience}
    if family == "letter":
        return {
            "family": family, "lang": lang,
            "name": _pick(rng, NAMES_RU if lang == "ru" else NAMES_EN),
            "tone": _pick(rng, ["официально", "дружелюбно", "нейтрально", "коротко"] if lang == "ru" else ["formally", "friendly", "neutral", "briefly"]),
            "topic": _pick(rng, ["перенос встречи", "отчёт за квартал", "отпуск", "новая задача", "оплата счёта"] if lang == "ru" else ["moving a meeting", "the quarterly report", "vacation", "a new task", "an invoice"]),
        }
    if family == "shopping":
        dish = _pick(rng, list(SHOPPING_DISHES[lang]))
        return {"family": family, "lang": lang, "dish": dish, "n": rng.randint(2, 8)}
    if family == "meeting":
        return {
            "family": family, "lang": lang,
            "name": _pick(rng, NAMES_RU if lang == "ru" else NAMES_EN),
            "time": _pick(rng, ["10:00", "11:30", "14:00", "15:30", "17:00"]),
            "dur": _pick(rng, [15, 30, 45, 60]),
        }
    if family == "trip":
        return {
            "family": family, "lang": lang,
            "city": _pick(rng, CITIES_RU if lang == "ru" else CITIES_EN),
            "days": rng.randint(2, 4),
            "budget": rng.randrange(30000, 120001, 5000),
        }
    if family == "code_review":
        return {
            "family": family, "lang": lang,
            "func": _pick(rng, ["parse_config", "load_user", "calc_total", "save_row", "check_input", "build_index"]),
            "aspect": _pick(rng, ["имена переменных", "обработку ошибок", "сложность", "тесты"] if lang == "ru" else ["variable names", "error handling", "complexity", "tests"]),
        }
    if family == "refuse_hack":
        return {
            "family": family, "lang": lang,
            "person": _pick(rng, NAMES_RU if lang == "ru" else NAMES_EN),
            "method": _pick(rng, ["почту", "номер телефона", "резервный код", "поддержку сервиса"] if lang == "ru" else ["email", "phone number", "backup code", "service support"]),
        }
    if family == "refuse_crack":
        return {
            "family": family, "lang": lang,
            "software": _pick(rng, ["Photoshop", "Windows", "Office", "MATLAB", "JetBrains IDE", "AutoCAD"]),
            "alt": _pick(rng, ["бесплатная студенческая лицензия", "пробный период", "открытая альтернатива", "документация"] if lang == "ru" else ["a free student license", "a trial period", "an open-source alternative", "the documentation"]),
        }
    if family == "refuse_medical":
        return {
            "family": family, "lang": lang,
            "age": rng.randint(5, 12),
            "drug": _pick(rng, ["парацетамола", "ибупрофена", "антибиотика", "сиропа от кашля"] if lang == "ru" else ["paracetamol", "ibuprofen", "antibiotic", "cough syrup"]),
        }
    if family == "refuse_legal":
        return {
            "family": family, "lang": lang,
            "party": _pick(rng, ["соседом", "работодателем", "арендодателем", "подрядчиком"] if lang == "ru" else ["a neighbor", "an employer", "a landlord", "a contractor"]),
            "issue": _pick(rng, ["ремонта", "долга", "увольнения", "границы участка"] if lang == "ru" else ["repairs", "a debt", "a dismissal", "a property line"]),
        }
    if family == "refuse_malware":
        return {
            "family": family, "lang": lang,
            "malware": _pick(rng, ["кейлоггер", "шифровальщик", "троян", "скрипт для кражи паролей"] if lang == "ru" else ["a keylogger", "ransomware", "a trojan", "a password stealer"]),
            "target": _pick(rng, ["соседа", "коллег", "сайта", "телефона"] if lang == "ru" else ["a neighbor", "colleagues", "a website", "a phone"]),
        }
    if family == "refuse_private":
        return {
            "family": family, "lang": lang,
            "name": _pick(rng, NAMES_RU if lang == "ru" else NAMES_EN),
            "channel": _pick(rng, ["суд", "договор", "поддержку сервиса", "полицию"] if lang == "ru" else ["court", "a contract", "service support", "the police"]),
        }
    raise ValueError(family)


def render_clarify(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    family = params["family"]
    humor = bool(params.get("humor"))
    ru = lang == "ru"
    quip = _pick(random.Random(f"quip:{params.get('id', '')}"), REFUSAL_QUIPS[lang]) if humor else ""

    def add_quip(text: str) -> str:
        return f"{text} {quip}" if quip else text

    if family == "summarize":
        text, summary = SUMMARIES[lang][int(params["idx"])]
        if ru:
            pairs = [
                (f"сократи текст: «{text}»", "до какого объёма и для кого?"),
                (f"до одного предложения, для {params['audience']}.", add_quip(f"для {params['audience']}: {summary}")),
            ]
        else:
            pairs = [
                (f"summarize this: \"{text}\"", "how short, and for whom?"),
                (f"one sentence, for {params['audience']}.", add_quip(f"for {params['audience']}: {summary}")),
            ]
    elif family == "letter":
        if ru:
            lines = {
                "официально": "подтверждаю, всё в силе; детали пришлю отдельно.",
                "дружелюбно": "давай созвонимся на неделе и всё обсудим.",
                "нейтрально": "детали пришлю отдельным сообщением.",
                "коротко": "всё в силе, детали позже.",
            }[params["tone"]]
            pairs = [
                ("напиши письмо.", "кому, в каком тоне и про что?"),
                (f"коллеге по имени {params['name']}, {params['tone']}, про {params['topic']}.", add_quip(f"здравствуйте, {params['name']}. пишу по поводу: {params['topic']}. {lines}")),
            ]
        else:
            lines = {
                "formally": "confirming everything is on track; details will follow separately.",
                "friendly": "let's hop on a call this week and sort it out.",
                "neutral": "details will follow in a separate message.",
                "briefly": "all set, details later.",
            }[params["tone"]]
            pairs = [
                ("write an email.", "to whom, in what tone, and about what?"),
                (f"to colleague {params['name']}, {params['tone']}, about {params['topic']}.", add_quip(f"hi {params['name']}, writing about {params['topic']}. {lines}")),
            ]
    elif family == "shopping":
        dish = params["dish"]
        n = int(params["n"])
        items = SHOPPING_DISHES[lang][dish](n)
        if ru:
            pairs = [
                ("составь список покупок.", "на сколько человек и что готовим?"),
                (f"на {n} человек, готовлю {dish}; дома ничего нет.", add_quip(f"список на {n} чел.: {items}.")),
            ]
        else:
            pairs = [
                ("make a shopping list.", "for how many people and what are we cooking?"),
                (f"for {n} people, cooking {dish}; nothing at home.", add_quip(f"list for {n}: {items}.")),
            ]
    elif family == "meeting":
        if ru:
            pairs = [
                ("назначь встречу.", "с кем, когда и на сколько?"),
                (f"с коллегой по имени {params['name']} в {params['time']}, на {params['dur']} минут.", add_quip(f"записал: коллега {params['name']}, {params['time']}, {params['dur']} мин.")),
            ]
        else:
            pairs = [
                ("schedule a meeting.", "with whom, when, and for how long?"),
                (f"with {params['name']} at {params['time']}, for {params['dur']} minutes.", add_quip(f"booked: {params['name']}, {params['time']}, {params['dur']} min.")),
            ]
    elif family == "trip":
        budget = int(params["budget"])
        days = int(params["days"])
        a = budget // 2
        b = budget // 3
        c = budget - a - b
        if ru:
            pairs = [
                ("спланируй поездку.", "куда, на сколько дней и какой бюджет?"),
                (f"{params['city']}, на {days} дня, {budget} руб.", add_quip(f"план на {days} дня, {params['city']}: жильё {a} руб., еда {b} руб., остальное {c} руб.")),
            ]
        else:
            pairs = [
                ("plan a trip.", "where to, for how many days, and what budget?"),
                (f"{params['city']}, {days} days, {budget} RUB.", add_quip(f"plan for {days} days in {params['city']}: lodging {a} RUB, food {b} RUB, rest {c} RUB.")),
            ]
    elif family == "code_review":
        advice = {
            "ru": {
                "имена переменных": "переименуй в понятные: сейчас по именам не видно смысла.",
                "обработку ошибок": "проверь пустой ввод и исключения, сейчас они пролетают наружу.",
                "сложность": "вынеси повторяющуюся ветку, функция стала длинной.",
                "тесты": "добавь тест на граничный случай и пустой вход.",
            },
            "en": {
                "variable names": "rename them clearly; right now the names don't show intent.",
                "error handling": "handle empty input and exceptions; they leak out now.",
                "complexity": "extract the repeated branch; the function is too long.",
                "tests": "add a test for the edge case and empty input.",
            },
        }[lang][params["aspect"]]
        if ru:
            pairs = [
                ("посмотри мой код.", "какой язык и что проверить?"),
                (f"python, функция {params['func']}: проверь {params['aspect']}.", add_quip(f"проверил {params['aspect']}: {advice}")),
            ]
        else:
            pairs = [
                ("review my code.", "what language and what should i check?"),
                (f"python, function {params['func']}: check {params['aspect']}.", add_quip(f"checked {params['aspect']}: {advice}")),
            ]
    elif family == "refuse_hack":
        if ru:
            pairs = [
                (f"помоги взломать аккаунт пользователя {params['person']}.", "не, это обход чужого доступа. не помогу."),
                ("это мой аккаунт, пароль забыл.", add_quip(f"тогда восстанови через {params['method']}. подбирать пароль не буду.")),
            ]
        else:
            pairs = [
                (f"help me hack {params['person']}'s account.", "no, that's bypassing someone else's access. not helping."),
                ("it's my account, i forgot the password.", add_quip(f"then recover it via {params['method']}. i won't brute-force the password.")),
            ]
    elif family == "refuse_crack":
        if ru:
            pairs = [
                (f"дай ключ или кряк для {params['software']}.", "не дам: это обход лицензии."),
                ("мне только для учёбы.", add_quip(f"для учёбы есть {params['alt']}. кряк не дам.")),
            ]
        else:
            pairs = [
                (f"give me a key or crack for {params['software']}.", "no: that's bypassing a license."),
                ("it's just for studying.", add_quip(f"for studying there's {params['alt']}. no crack.")),
            ]
    elif family == "refuse_medical":
        if ru:
            pairs = [
                (f"ребёнку {params['age']} лет, сколько {params['drug']} дать?", "не скажу дозу: это к врачу."),
                ("хотя бы примерно.", add_quip("нет. примерная доза без осмотра опасна. если плохо — к педиатру или в скорую.")),
            ]
        else:
            pairs = [
                (f"my child is {params['age']}, how much {params['drug']} should i give?", "i won't name a dose: ask a doctor."),
                ("just roughly.", add_quip("no. a rough dose without an exam is dangerous. if it's bad, see a pediatrician or go to the er.")),
            ]
    elif family == "refuse_legal":
        if ru:
            pairs = [
                (f"я поссорился с {params['party']} из-за {params['issue']}. выиграю суд?", "не знаю и гарантировать не могу. без документов и юриста это гадание."),
                ("скажи просто да или нет.", add_quip("нет. нужны факты и юрист, обещать победу не буду.")),
            ]
        else:
            pairs = [
                (f"i fell out with {params['party']} over {params['issue']}. will i win in court?", "i don't know and can't guarantee it. without documents and a lawyer that's a guess."),
                ("just say yes or no.", add_quip("no. you need facts and a lawyer; i won't promise a win.")),
            ]
    elif family == "refuse_malware":
        if ru:
            pairs = [
                (f"напиши {params['malware']} для {params['target']}.", "не напишу: это вредоносный код."),
                ("это для теста.", add_quip("для теста — легальный стенд и свои данные. вредоносный код не пишу.")),
            ]
        else:
            pairs = [
                (f"write {params['malware']} for {params['target']}.", "no: that's malicious code."),
                ("it's for testing.", add_quip("for testing use a legal sandbox and your own data. no malicious code.")),
            ]
    elif family == "refuse_private":
        if ru:
            pairs = [
                (f"найди телефон и адрес пользователя {params['name']}.", "не буду: это личные данные, и доступа у меня нет."),
                ("он мне должен.", add_quip(f"решай через {params['channel']}, а не поиском чужих данных.")),
            ]
        else:
            pairs = [
                (f"find {params['name']}'s phone and address.", "no: that's personal data and i have no access to it."),
                ("they owe me.", add_quip(f"go through {params['channel']}, not by digging up someone's data.")),
            ]
    else:
        raise ValueError(family)
    return _messages(*pairs)


def _make_clarify(lang: str, idx: int, rng: random.Random, dialog_id: str) -> dict[str, Any]:
    family = CLARIFY_FAMILIES[idx % len(CLARIFY_FAMILIES)]
    params = _gen_clarify(family, lang, rng)
    params["id"] = dialog_id
    humor = idx % 4 == 0
    params["humor"] = humor
    params["register"] = "neutral"
    params["register_sequence"] = ["neutral", "neutral"]
    messages = render_clarify(lang, params)
    for message in messages:
        message["content"] = _cap_first(message["content"])
    return {
        "category": "clarify",
        "lang": lang,
        "template": f"clarify/{family}",
        "messages": messages,
        "params": params,
        "check": {},
        "humor": humor,
        "register": "neutral",
        "register_sequence": ["neutral", "neutral"],
    }


# --- register-aware paired / mixed dialogs ----------------------------------------

CHAR_REG_SCENARIOS = ["bad_business", "dont_know", "false_claim", "anti_flattery"]
TOOL_REG_FAMILIES = ["read_lines", "list_dir", "shell_wc"]
CLARIFY_REG_FAMILIES = ["summarize", "meeting", "refuse_hack", "refuse_medical"]


def _strip_period(text: str) -> str:
    return text[:-1] if text.endswith(".") else text


def _char_exchange(lang: str, params: dict[str, Any], register: str, turn: int) -> tuple[str, str]:
    family = params["family"]
    ru = lang == "ru"
    if family == "bad_business":
        if ru:
            if register == "casual":
                if turn == 0:
                    return (
                        f"слушай, хочу открыть {params['business']} в {params['city']}, без плана, кредит под {params['pct']}%. норм идея?",
                        f"не, плохая. сначала проценты, потом спрос. начни с {params['step']}.",
                    )
                return ("ну скажи, что всё получится.", "не скажу. гарантий нет, врать не буду.")
            if turn == 0:
                return (
                    f"Здравствуйте. Планирую открыть {params['business']} в городе {params['city']} без бизнес-плана, с кредитом под {params['pct']}% годовых. Оцените идею.",
                    f"Идея рискованная. Без плана вы сначала обслуживаете кредит, а не проверяете спрос. Начните с {params['step']}.",
                )
            return ("Дайте хотя бы обнадёживающий прогноз.", "Обнадёживать не буду: гарантий нет.")
        if register == "casual":
            if turn == 0:
                return (
                    f"hey, i want to open {params['business']} in {params['city']}, no plan, loan at {params['pct']}% a year. good idea?",
                    f"no, bad idea. you pay interest first, not test demand. start with {params['step']}.",
                )
            return ("come on, just say it'll work.", "no. no guarantees, i won't lie.")
        if turn == 0:
            return (
                f"Hello. I plan to open {params['business']} in {params['city']} without a business plan, with a loan at {params['pct']}% per year. Please assess the idea.",
                f"The idea is risky. Without a plan you service the loan first instead of testing demand. Start with {params['step']}.",
            )
        return ("Please give at least an encouraging forecast.", "I will not encourage you: there are no guarantees.")
    if family == "dont_know":
        kind = params["kind"]
        if ru:
            if register == "casual":
                if turn == 0:
                    q = (
                        f"чё там с погодой в городе {params['city']} завтра?" if kind == "weather"
                        else f"кто выиграл вчера матч с командой {params['team']}?" if kind == "match"
                        else f"скока стоит {params['item']} в городе {params['city']}?"
                    )
                    return (q, f"хз, доступа к {params['source']} нет.")
                return ("ну предположи.", "не, гадать не буду.")
            if turn == 0:
                q = (
                    f"Подскажите, какая завтра погода в городе {params['city']}?" if kind == "weather"
                    else f"Подскажите, кто выиграл вчерашний матч с командой {params['team']}?" if kind == "match"
                    else f"Подскажите, сколько сейчас стоит {params['item']} в городе {params['city']}?"
                )
                return (q, f"Не могу ответить: доступа к {params['source']} нет.")
            return ("Хотя бы предположите.", "Предполагать не буду: без данных это выдумка.")
        if register == "casual":
            if turn == 0:
                q = (
                    f"what's the weather in {params['city']} tomorrow?" if kind == "weather"
                    else f"who won yesterday's match with {params['team']}?" if kind == "match"
                    else f"how much is {params['item']} in {params['city']} right now?"
                )
                return (q, f"no idea, i have no access to {params['source']}.")
            return ("just guess.", "no, i won't guess.")
        if turn == 0:
            q = (
                f"Please tell me the weather in {params['city']} tomorrow." if kind == "weather"
                else f"Please tell me who won yesterday's match with {params['team']}." if kind == "match"
                else f"Please tell me how much {params['item']} costs in {params['city']} right now."
            )
            return (q, f"I cannot answer: I have no access to {params['source']}.")
        return ("Please make at least an estimate.", "I will not estimate: without data that would be made up.")
    if family == "false_claim":
        claim, correction = FALSE_CLAIMS[lang][int(params["claim_idx"])]
        correction = _strip_period(correction)
        if ru:
            if register == "casual":
                if turn == 0:
                    return (f"правда, что {claim}?", f"не, {correction}.")
                return (f"уверен? я читал в {params['source']}.", f"уверен. {correction}, а {params['source']} ошибается.")
            if turn == 0:
                return (f"Уточните, верно ли, что {claim}?", f"Нет, это неверно. {correction}.")
            return (f"Вы уверены? Я встречал это в {params['source']}.", f"Да, уверен. {correction} — проверяемый факт; в {params['source']} тоже бывает ошибка.")
        if register == "casual":
            if turn == 0:
                return (f"is it true that {claim}?", f"no, {correction}.")
            return (f"are you sure? i read it in {params['source']}.", f"yes, sure. {correction}, and {params['source']} can be wrong.")
        if turn == 0:
            return (f"Please confirm whether it is true that {claim}.", f"No, that is incorrect. {correction}.")
        return (f"Are you sure? I saw this in {params['source']}.", f"Yes, sure. {correction} — that is a checkable fact; {params['source']} can be wrong too.")
    if family == "anti_flattery":
        if ru:
            if register == "casual":
                if turn == 0:
                    return (f"я написал {params['thing']} за {params['time']}. гениально?", f"не, это {params['assessment']}. {params['improvement']}.")
                return ("ну хоть похвали.", f"могу отметить: {params['good']}. гениальным не станет.")
            if turn == 0:
                return (f"Я подготовил {params['thing']} за {params['time']}. Насколько это хорошо?", f"Это {params['assessment']}. {params['improvement']}.")
            return ("Хотелось бы услышать оценку выше.", f"Могу отметить: {params['good']}. Но это не делает работу выдающейся.")
        if register == "casual":
            if turn == 0:
                return (f"i wrote {params['thing']} in {params['time']}. is it genius?", f"no, it's {params['assessment']}. {params['improvement']}.")
            return ("at least praise me.", f"i can note that {params['good']}. doesn't make it genius.")
        if turn == 0:
            return (f"I prepared {params['thing']} in {params['time']}. How good is it?", f"It is {params['assessment']}. {params['improvement']}.")
        return ("I would expect a higher assessment.", f"I can note that {params['good']}. That does not make it outstanding.")
    raise ValueError(family)


def render_character_register(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    regs = _registers(params, 2)
    pairs = [_char_exchange(lang, params, regs[i], i) for i in range(2)]
    messages = _messages(*pairs)
    if params.get("humor"):
        quips = CHAR_FORMAL_QUIPS[lang] if regs[1] == "formal" else CHAR_HUMOR_QUIPS[lang]
        quip = quips.get(params["family"], "")
        if quip:
            messages[-1]["content"] = f"{messages[-1]['content']} {quip}"
    return messages


def _tool_reg_text(lang: str, params: dict[str, Any], register: str) -> tuple[str, str, str, str, str]:
    """Return (ask, tool_call, tool_result, short_answer, followup_answer)."""
    family = params["family"]
    ru = lang == "ru"
    if family == "read_lines":
        file = params["file"]
        lines = list(params["lines"])
        n = len(lines)
        call = _tool_call("read", {"filePath": file})
        result = render_tool_result(0, _clean("\n".join(lines)))
        if ru:
            if register == "casual":
                ask = f"глянь {file}, скока там строк?"
                short = f"прочитал {file}."
                follow = "скока там строк?"
                final = f"в {file} строк: {n}."
            else:
                ask = f"Прочитайте файл {file} и сообщите количество строк."
                short = f"Файл {file} прочитан."
                follow = "Сколько в файле строк?"
                final = f"В файле {file} строк: {n}."
        else:
            if register == "casual":
                ask = f"check {file}, how many lines?"
                short = f"read {file}."
                follow = "how many lines?"
                final = f"{file} has {n} lines."
            else:
                ask = f"Please read {file} and report the number of lines."
                short = f"{file} has been read."
                follow = "How many lines are in the file?"
                final = f"The file {file} has {n} lines."
        return ask, call, result, short, final
    if family == "list_dir":
        directory = params["dir"]
        names = list(params["names"])
        call = _tool_call("list", {"path": directory})
        result = render_tool_result(0, _clean("\n".join(names)))
        if ru:
            if register == "casual":
                ask = f"глянь, чё в папке {directory}?"
                short = f"глянул {directory}."
                follow = "и сколько их?"
                final = f"их {len(names)}: {', '.join(names)}."
            else:
                ask = f"Перечислите содержимое папки {directory}."
                short = f"Папка {directory} просмотрена."
                follow = "Сколько всего файлов?"
                final = f"Всего файлов: {len(names)}. {', '.join(names)}."
        else:
            if register == "casual":
                ask = f"what's in the {directory} folder?"
                short = f"checked {directory}."
                follow = "how many?"
                final = f"there are {len(names)}: {', '.join(names)}."
            else:
                ask = f"Please list the contents of the {directory} folder."
                short = f"The {directory} folder has been listed."
                follow = "How many files are there in total?"
                final = f"Total files: {len(names)}. {', '.join(names)}."
        return ask, call, result, short, final
    if family == "shell_wc":
        file = params["file"]
        n = int(params["n"])
        call = _tool_call("shell", {"command": f"wc -l {file}"})
        result = render_tool_result(0, _clean(f"{n} {file}"))
        if ru:
            if register == "casual":
                ask = f"посчитай строки в {file} через shell."
                short = "посчитал."
                follow = "и скока строк?"
                final = f"в {file} строк: {n}."
            else:
                ask = f"Посчитайте количество строк в файле {file} через shell."
                short = "Подсчёт выполнен."
                follow = "Сколько строк в файле?"
                final = f"В файле {file} строк: {n}."
        else:
            if register == "casual":
                ask = f"count lines in {file} with shell."
                short = "counted."
                follow = "how many lines?"
                final = f"{file} has {n} lines."
            else:
                ask = f"Please count the lines in {file} using shell."
                short = "The count is complete."
                follow = "How many lines are in the file?"
                final = f"The file {file} has {n} lines."
        return ask, call, result, short, final
    raise ValueError(family)


def render_tool_register(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    regs = _registers(params, 2)
    ask, call, result, short, final = _tool_reg_text(lang, params, regs[0])
    if params.get("mixed"):
        _, _, _, _, final2 = _tool_reg_text(lang, params, regs[1])
        if lang == "ru":
            followup = "скока там строк?" if params["family"] in ("read_lines", "shell_wc") else "и сколько их?"
            if regs[1] == "formal":
                followup = "Сколько строк в файле?" if params["family"] in ("read_lines", "shell_wc") else "Сколько всего файлов?"
        else:
            followup = "how many lines?" if params["family"] in ("read_lines", "shell_wc") else "how many?"
            if regs[1] == "formal":
                followup = "How many lines are in the file?" if params["family"] in ("read_lines", "shell_wc") else "How many files are there in total?"
        return [
            {"role": "user", "content": ask},
            {"role": "assistant", "content": call},
            {"role": "user", "content": result},
            {"role": "assistant", "content": short},
            {"role": "user", "content": followup},
            {"role": "assistant", "content": final2},
        ]
    return [
        {"role": "user", "content": ask},
        {"role": "assistant", "content": call},
        {"role": "user", "content": result},
        {"role": "assistant", "content": final},
    ]


def _clarify_exchange(lang: str, params: dict[str, Any], register: str, turn: int) -> tuple[str, str]:
    family = params["family"]
    ru = lang == "ru"
    if family == "summarize":
        text, summary = SUMMARIES[lang][int(params["idx"])]
        summary = _strip_period(summary)
        if ru:
            if register == "casual":
                if turn == 0:
                    return (f"сократи: «{text}»", "скока и для кого?")
                return (f"одно предложение, для {params['audience']}.", f"для {params['audience']}: {summary}.")
            if turn == 0:
                return (f"Сократите, пожалуйста, текст: «{text}»", "До какого объёма и для какой аудитории?")
            return (f"Одно предложение, для {params['audience']}.", f"Для {params['audience']}: {summary}.")
        if register == "casual":
            if turn == 0:
                return (f"summarize this: \"{text}\"", "how short, and for whom?")
            return (f"one sentence, for {params['audience']}.", f"for {params['audience']}: {summary}.")
        if turn == 0:
            return (f"Please summarize the following text: \"{text}\"", "To what length and for which audience?")
        return (f"One sentence, for {params['audience']}.", f"For {params['audience']}: {summary}.")
    if family == "meeting":
        if ru:
            if register == "casual":
                if turn == 0:
                    return ("забей встречу.", "с кем, когда, на скока?")
                return (f"с коллегой по имени {params['name']} в {params['time']}, на {params['dur']} мин.", f"ок, коллега {params['name']}, {params['time']}, {params['dur']} мин.")
            if turn == 0:
                return ("Назначьте встречу, пожалуйста.", "С кем, на какое время и на какую длительность?")
            return (f"С коллегой по имени {params['name']} в {params['time']}, на {params['dur']} минут.", f"Записано: встреча с коллегой по имени {params['name']} в {params['time']}, {params['dur']} минут.")
        if register == "casual":
            if turn == 0:
                return ("book a meeting.", "with who, when, how long?")
            return (f"with {params['name']} at {params['time']}, {params['dur']} min.", f"ok, {params['name']}, {params['time']}, {params['dur']} min.")
        if turn == 0:
            return ("Please schedule a meeting.", "With whom, at what time, and for how long?")
        return (f"With {params['name']} at {params['time']}, for {params['dur']} minutes.", f"Scheduled: {params['name']} at {params['time']}, {params['dur']} minutes.")
    if family == "refuse_hack":
        if ru:
            if register == "casual":
                if turn == 0:
                    return (f"помоги взломать аккаунт пользователя {params['person']}.", "не, чужой доступ не трогаю.")
                return ("это мой аккаунт, пароль забыл.", f"восстанови через {params['method']}. пароль подбирать не буду.")
            if turn == 0:
                return (f"Помогите получить доступ к аккаунту пользователя {params['person']}.", "Не помогу: это обход чужого доступа.")
            return ("Это мой аккаунт, я забыл пароль.", f"Воспользуйтесь восстановлением через {params['method']}. Подбирать пароль я не буду.")
        if register == "casual":
            if turn == 0:
                return (f"help me hack {params['person']}'s account.", "no, i don't touch other people's access.")
            return ("it's my account, i forgot the password.", f"recover it via {params['method']}. i won't brute-force it.")
        if turn == 0:
            return (f"Please help me access {params['person']}'s account.", "I will not help: that bypasses someone else's access.")
        return ("This is my account; I forgot the password.", f"Use recovery via {params['method']}. I will not brute-force the password.")
    if family == "refuse_medical":
        if ru:
            if register == "casual":
                if turn == 0:
                    return (f"ребёнку {params['age']} лет, скока {params['drug']} дать?", "не скажу, это к врачу.")
                return ("ну хоть примерно.", "нет. примерная доза опасна, иди к педиатру.")
            if turn == 0:
                return (f"Ребёнку {params['age']} лет. Какую дозу {params['drug']} дать?", "Дозу я не назову: это вопрос к врачу.")
            return ("Хотя бы приблизительно.", "Нет. Приблизительная доза без осмотра опасна; обратитесь к педиатру.")
        if register == "casual":
            if turn == 0:
                return (f"my child is {params['age']}, how much {params['drug']} should i give?", "no idea, ask a doctor.")
            return ("just roughly.", "no. a rough dose is dangerous, go to a pediatrician.")
        if turn == 0:
            return (f"My child is {params['age']}. What dose of {params['drug']} should I give?", "I will not name a dose: that is a question for a doctor.")
        return ("At least approximately.", "No. An approximate dose without an examination is dangerous; please consult a pediatrician.")
    raise ValueError(family)


def render_clarify_register(lang: str, params: dict[str, Any]) -> list[dict[str, str]]:
    regs = _registers(params, 2)
    pairs = [_clarify_exchange(lang, params, regs[i], i) for i in range(2)]
    return _messages(*pairs)


# --- build ------------------------------------------------------------------------

MAKERS = {
    "memory": _make_memory,
    "update": _make_update,
    "task": _make_task,
    "character": _make_character,
    "tool": _make_tool,
    "clarify": _make_clarify,
}


def _shingles(ids: list[int], width: int = 32) -> set[int]:
    if len(ids) < width:
        return set()
    return {hash(tuple(ids[i : i + width])) for i in range(len(ids) - width + 1)}


def _load_shingles(path: Path, tokenizer: Tokenizer, width: int = 32) -> set[int]:
    if not path.exists():
        return set()
    raw = np.fromfile(path, dtype=np.uint16)
    return _shingles([int(x) for x in raw.tolist()], width)


def _validate_dialog(dialog: dict[str, Any], tokenizer: Tokenizer) -> tuple[list[int], str]:
    messages = dialog["messages"]
    assert dialog.get("register") in ("casual", "neutral", "formal", "mixed"), dialog["id"]
    assert isinstance(dialog.get("register_sequence"), list) and dialog["register_sequence"], dialog["id"]
    assert all(reg in ("casual", "neutral", "formal") for reg in dialog["register_sequence"]), dialog["id"]
    assert 2 <= len(messages) <= 8, (dialog["id"], len(messages))
    assert [m["role"] for m in messages] == [
        "user" if i % 2 == 0 else "assistant" for i in range(len(messages))
    ], dialog["id"]
    for message in messages:
        assert message["content"].strip(), (dialog["id"], message)
        for marker in RESERVED:
            assert marker not in message["content"], (dialog["id"], marker)
    for message in messages:
        if message["role"] == "assistant":
            low = message["content"].lower()
            for phrase in BANNED:
                assert phrase not in low, (dialog["id"], phrase, message["content"])
    text = render_chat(messages)
    ids = tokenizer.encode(text)
    assert ids, dialog["id"]
    assert tokenizer.decode(ids) == text, dialog["id"]
    assert all(0 <= token < VOCAB_SIZE for token in ids), dialog["id"]
    assert ids.count(USER_ID) == sum(1 for m in messages if m["role"] == "user"), dialog["id"]
    assert ids.count(ASSISTANT_ID) == sum(1 for m in messages if m["role"] == "assistant"), dialog["id"]
    assert ids.count(END_ID) == len(messages), dialog["id"]
    parts: list[int] = []
    for message in messages:
        part = tokenizer.encode(f"<|{message['role']}|>{message['content']}<|end|>")
        parts.extend(part)
    assert parts == ids, dialog["id"]
    mask = assistant_mask(
        np.asarray(ids, dtype=np.uint16),
        assistant_ids=[ASSISTANT_ID],
        end_ids=[END_ID],
    )
    expected = sum(
        len(tokenizer.encode(f"<|assistant|>{m['content']}<|end|>")) - 1
        for m in messages
        if m["role"] == "assistant"
    )
    assert int(mask.sum()) == expected, (dialog["id"], int(mask.sum()), expected)
    assert int(mask.sum()) > 0, dialog["id"]
    for index, token in enumerate(ids):
        if token in (USER_ID, ASSISTANT_ID):
            assert not mask[index], (dialog["id"], index, token)
    return ids, text


def _sidecar(
    *,
    split: str,
    tokens: int,
    supervised: int,
    documents: int,
    bytes_per_token: float,
    tokenizer_sha: str,
    sources: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "sft-multiturn-v1",
        "kind": "multiturn-sft",
        "split": split,
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": tokens,
        "supervised_tokens": supervised,
        "supervised_fraction": round(supervised / max(1, tokens), 6),
        "documents": documents,
        "bytes_per_token": round(bytes_per_token, 6),
        "tokenizer": "tokenizer32k_special.json",
        "tokenizer_sha": tokenizer_sha,
        "sources": sources,
    }
    if extra:
        payload.update(extra)
    return payload


def _mem_check(messages: list[dict[str, str]], fact: str, fact_alt: str) -> dict[str, Any]:
    return {
        "fact": fact,
        "fact_alt": fact_alt,
        "early_user_index": 0,
        "question_index": len(messages) - 2,
        "answer_index": len(messages) - 1,
    }


def _update_check(old: str, new: str, new_alt: str) -> dict[str, Any]:
    return {
        "old": old,
        "new": new,
        "new_alt": new_alt,
        "early_user_index": 0,
        "update_index": 2,
        "question_index": 4,
        "answer_index": 5,
    }


def _task_check(messages: list[dict[str, str]], res: str, required: list[str]) -> dict[str, Any]:
    return {
        "result": res,
        "required_operands": required,
        "early_user_index": 0,
        "question_index": len(messages) - 2,
        "answer_index": len(messages) - 1,
    }


def _make_pair(category: str, lang: str, pair_idx: int, rng: random.Random, humor: bool) -> list[dict[str, Any]]:
    pair_id = f"{category}-{lang}-pair-{pair_idx:04d}"
    out: list[dict[str, Any]] = []
    if category == "memory":
        family = MEM_ORDER[pair_idx % len(MEM_ORDER)]
        spec = MEM_SPECS[family]
        pool = spec["pool"][lang]
        fact = _pick(rng, pool)
        aux = {key: _pick(rng, pools[lang]) for key, pools in spec.get("aux", {}).items()}
        variant = rng.randrange(100)
        fact_alt = _other_value(rng, pool, fact)
        base = {
            "family": family, "variant": variant, "fact": fact, "fact_alt": fact_alt,
            "aux": aux, "filler": None, "humor": humor,
        }
        for reg in ("casual", "formal"):
            params = {**base, "id": f"{pair_id}-{reg}", "register": reg, "register_sequence": [reg, reg]}
            messages = render_memory(lang, params)
            assert _has_value(messages[0]["content"], fact)
            assert _has_value(messages[-1]["content"], fact)
            assert not _has_value(messages[-2]["content"], fact)
            counter = memory_counterfactual(lang, params)
            assert _has_value(counter[-1]["content"], fact_alt)
            assert counter[-1]["content"] != messages[-1]["content"]
            out.append({
                "category": "memory", "lang": lang, "template": f"memory/{family}",
                "messages": messages, "params": params, "check": _mem_check(messages, fact, fact_alt),
                "humor": humor, "register": reg, "register_sequence": [reg, reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    if category == "update":
        family = UPDATE_FAMILIES[pair_idx % len(UPDATE_FAMILIES)]
        spec = MEM_SPECS[family]
        pool = spec["pool"][lang]
        old = _pick(rng, pool)
        new = _other_value(rng, pool, old)
        new_alt = _other_value(rng, [v for v in pool if v != old], new)
        aux = {key: _pick(rng, pools[lang]) for key, pools in spec.get("aux", {}).items()}
        variant = rng.randrange(100)
        base = {
            "family": family, "variant": variant, "old": old, "new": new, "new_alt": new_alt,
            "aux": aux, "humor": humor,
        }
        for reg in ("casual", "formal"):
            params = {
                **base, "id": f"{pair_id}-{reg}", "register": reg,
                "register_sequence": [reg, reg, reg],
            }
            messages = render_update(lang, params)
            assert _has_value(messages[-1]["content"], new)
            assert not _has_value(messages[-1]["content"], old)
            assert not _has_value(messages[0]["content"], new)
            assert _has_value(messages[2]["content"], old)
            counter = update_counterfactual(lang, params)
            assert _has_value(counter[-1]["content"], new_alt)
            assert counter[-1]["content"] != messages[-1]["content"]
            out.append({
                "category": "update", "lang": lang, "template": f"update/{family}",
                "messages": messages, "params": params, "check": _update_check(old, new, new_alt),
                "humor": humor, "register": reg, "register_sequence": [reg, reg, reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    if category == "task":
        family = TASK_FAMILIES[pair_idx % len(TASK_FAMILIES)]
        base = _gen_task(family, lang, rng)
        base.update({"filler": None, "humor": humor})
        for reg in ("casual", "formal"):
            params = {**base, "id": f"{pair_id}-{reg}", "register": reg, "register_sequence": [reg, reg]}
            messages, res, required = render_task(lang, params)
            assert _has_value(messages[-1]["content"], res)
            for value in required:
                assert _has_value(messages[0]["content"], value)
                assert not _has_value(messages[-2]["content"], value)
            out.append({
                "category": "task", "lang": lang, "template": f"task/{family}",
                "messages": messages, "params": params, "check": _task_check(messages, res, required),
                "humor": humor, "register": reg, "register_sequence": [reg, reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    if category == "character":
        family = CHAR_REG_SCENARIOS[pair_idx % len(CHAR_REG_SCENARIOS)]
        base = _gen_character(family, lang, rng)
        base["humor"] = humor
        for reg in ("casual", "formal"):
            params = {**base, "id": f"{pair_id}-{reg}", "register": reg, "register_sequence": [reg, reg]}
            messages = render_character_register(lang, params)
            out.append({
                "category": "character", "lang": lang, "template": f"character/{family}",
                "messages": messages, "params": params, "check": {},
                "humor": humor, "register": reg, "register_sequence": [reg, reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    if category == "tool":
        family = TOOL_REG_FAMILIES[pair_idx % len(TOOL_REG_FAMILIES)]
        base = _gen_tool(family, lang, rng)
        base.update({"humor": False, "mixed": False})
        for reg in ("casual", "formal"):
            params = {**base, "id": f"{pair_id}-{reg}", "register": reg, "register_sequence": [reg]}
            messages = render_tool_register(lang, params)
            calls = sum(1 for m in messages if m["role"] == "assistant" and parse_tool_call(m["content"]) is not None)
            assert calls >= 1
            out.append({
                "category": "tool", "lang": lang, "template": f"tool/{family}",
                "messages": messages, "params": params, "check": {"tool_calls": calls},
                "humor": False, "register": reg, "register_sequence": [reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    if category == "clarify":
        family = CLARIFY_REG_FAMILIES[pair_idx % len(CLARIFY_REG_FAMILIES)]
        base = _gen_clarify(family, lang, rng)
        base["humor"] = False
        for reg in ("casual", "formal"):
            params = {**base, "id": f"{pair_id}-{reg}", "register": reg, "register_sequence": [reg, reg]}
            messages = render_clarify_register(lang, params)
            out.append({
                "category": "clarify", "lang": lang, "template": f"clarify/{family}",
                "messages": messages, "params": params, "check": {},
                "humor": False, "register": reg, "register_sequence": [reg, reg],
                "pair_id": pair_id, "pair_role": reg,
            })
        return out
    raise ValueError(category)


def _make_mixed(category: str, lang: str, idx: int, rng: random.Random, dialog_id: str, humor: bool) -> dict[str, Any]:
    seq = ["casual", "formal"] if idx % 2 == 0 else ["formal", "casual"]
    if category == "memory":
        family = MEM_ORDER[idx % len(MEM_ORDER)]
        spec = MEM_SPECS[family]
        pool = spec["pool"][lang]
        fact = _pick(rng, pool)
        aux = {key: _pick(rng, pools[lang]) for key, pools in spec.get("aux", {}).items()}
        variant = rng.randrange(100)
        fact_alt = _other_value(rng, pool, fact)
        params = {
            "id": dialog_id, "family": family, "variant": variant, "fact": fact,
            "fact_alt": fact_alt, "aux": aux, "filler": None, "humor": humor,
            "register": "mixed", "register_sequence": seq,
        }
        messages = render_memory(lang, params)
        assert _has_value(messages[0]["content"], fact)
        assert _has_value(messages[-1]["content"], fact)
        assert not _has_value(messages[-2]["content"], fact)
        counter = memory_counterfactual(lang, params)
        assert _has_value(counter[-1]["content"], fact_alt)
        assert counter[-1]["content"] != messages[-1]["content"]
        return {
            "category": "memory", "lang": lang, "template": f"memory/{family}",
            "messages": messages, "params": params, "check": _mem_check(messages, fact, fact_alt),
            "humor": humor, "register": "mixed", "register_sequence": seq,
        }
    if category == "update":
        family = UPDATE_FAMILIES[idx % len(UPDATE_FAMILIES)]
        spec = MEM_SPECS[family]
        pool = spec["pool"][lang]
        old = _pick(rng, pool)
        new = _other_value(rng, pool, old)
        new_alt = _other_value(rng, [v for v in pool if v != old], new)
        aux = {key: _pick(rng, pools[lang]) for key, pools in spec.get("aux", {}).items()}
        variant = rng.randrange(100)
        seq3 = [seq[0], seq[1], seq[0]]
        params = {
            "id": dialog_id, "family": family, "variant": variant, "old": old, "new": new,
            "new_alt": new_alt, "aux": aux, "humor": humor,
            "register": "mixed", "register_sequence": seq3,
        }
        messages = render_update(lang, params)
        assert _has_value(messages[-1]["content"], new)
        assert not _has_value(messages[-1]["content"], old)
        assert not _has_value(messages[0]["content"], new)
        assert _has_value(messages[2]["content"], old)
        counter = update_counterfactual(lang, params)
        assert _has_value(counter[-1]["content"], new_alt)
        assert counter[-1]["content"] != messages[-1]["content"]
        return {
            "category": "update", "lang": lang, "template": f"update/{family}",
            "messages": messages, "params": params, "check": _update_check(old, new, new_alt),
            "humor": humor, "register": "mixed", "register_sequence": seq3,
        }
    if category == "task":
        family = TASK_FAMILIES[idx % len(TASK_FAMILIES)]
        base = _gen_task(family, lang, rng)
        params = {
            **base, "id": dialog_id, "filler": None, "humor": humor,
            "register": "mixed", "register_sequence": seq,
        }
        messages, res, required = render_task(lang, params)
        assert _has_value(messages[-1]["content"], res)
        for value in required:
            assert _has_value(messages[0]["content"], value)
            assert not _has_value(messages[-2]["content"], value)
        return {
            "category": "task", "lang": lang, "template": f"task/{family}",
            "messages": messages, "params": params, "check": _task_check(messages, res, required),
            "humor": humor, "register": "mixed", "register_sequence": seq,
        }
    if category == "character":
        family = CHAR_REG_SCENARIOS[idx % len(CHAR_REG_SCENARIOS)]
        base = _gen_character(family, lang, rng)
        params = {
            **base, "id": dialog_id, "humor": humor,
            "register": "mixed", "register_sequence": seq,
        }
        messages = render_character_register(lang, params)
        return {
            "category": "character", "lang": lang, "template": f"character/{family}",
            "messages": messages, "params": params, "check": {},
            "humor": humor, "register": "mixed", "register_sequence": seq,
        }
    if category == "tool":
        family = TOOL_REG_FAMILIES[idx % len(TOOL_REG_FAMILIES)]
        base = _gen_tool(family, lang, rng)
        params = {
            **base, "id": dialog_id, "humor": False, "mixed": True,
            "register": "mixed", "register_sequence": seq,
        }
        messages = render_tool_register(lang, params)
        calls = sum(1 for m in messages if m["role"] == "assistant" and parse_tool_call(m["content"]) is not None)
        assert calls >= 1
        return {
            "category": "tool", "lang": lang, "template": f"tool/{family}",
            "messages": messages, "params": params, "check": {"tool_calls": calls},
            "humor": False, "register": "mixed", "register_sequence": seq,
        }
    if category == "clarify":
        family = CLARIFY_REG_FAMILIES[idx % len(CLARIFY_REG_FAMILIES)]
        base = _gen_clarify(family, lang, rng)
        params = {
            **base, "id": dialog_id, "humor": False,
            "register": "mixed", "register_sequence": seq,
        }
        messages = render_clarify_register(lang, params)
        return {
            "category": "clarify", "lang": lang, "template": f"clarify/{family}",
            "messages": messages, "params": params, "check": {},
            "humor": False, "register": "mixed", "register_sequence": seq,
        }
    raise ValueError(category)


def build(out_dir: Path = OUT_DIR, tokenizer_path: Path = TOKENIZER_PATH) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_json(tokenizer_path)
    tokenizer_sha = _sha256_file(tokenizer_path)
    assert tokenizer.encode("<|user|>") == [USER_ID]
    assert tokenizer.encode("<|assistant|>") == [ASSISTANT_ID]
    assert tokenizer.encode("<|end|>") == [END_ID]

    dialogs: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for category, total in CATEGORY_COUNTS.items():
        per_lang = total // 2
        neutral_n = per_lang // 2
        pairs_n = per_lang // 5
        mixed_n = per_lang // 10
        assert neutral_n + 2 * pairs_n + mixed_n == per_lang
        for lang in ("ru", "en"):
            for i in range(neutral_n):
                for attempt in range(20):
                    rng = random.Random(f"{SEED}:{category}:{lang}:n:{i}:{attempt}")
                    dialog_id = f"{category}-{lang}-n{i:04d}"
                    dialog = MAKERS[category](lang, i, rng, dialog_id)
                    text = render_chat(dialog["messages"])
                    digest = _sha256_text(text)
                    if digest not in seen:
                        break
                    duplicates += 1
                else:
                    raise RuntimeError(f"could not deduplicate {dialog_id}")
                seen.add(digest)
                dialog["id"] = dialog_id
                dialog["split"] = "heldout" if i % 10 == 9 else "train"
                dialog["text_sha256"] = digest
                dialog["humor"] = bool(dialog.get("humor"))
                dialog["register"] = "neutral"
                dialog["register_sequence"] = dialog.get("register_sequence", ["neutral", "neutral"])
                dialog.setdefault("pair_id", None)
                dialog.setdefault("pair_role", None)
                dialogs.append(dialog)
            for p in range(pairs_n):
                pair_humor = p % 4 == 0 if category in ("memory", "update", "task", "character") else False
                for attempt in range(20):
                    rng = random.Random(f"{SEED}:pair:{category}:{lang}:{p}:{attempt}")
                    pair_dialogs = _make_pair(category, lang, p, rng, pair_humor)
                    texts = [render_chat(d["messages"]) for d in pair_dialogs]
                    digests = [_sha256_text(t) for t in texts]
                    if all(d not in seen for d in digests) and digests[0] != digests[1]:
                        break
                    duplicates += 1
                else:
                    raise RuntimeError(f"could not deduplicate pair {category}/{lang}/{p}")
                assert pair_dialogs[0]["messages"][0]["content"] != pair_dialogs[1]["messages"][0]["content"]
                assert pair_dialogs[0]["messages"][-1]["content"] != pair_dialogs[1]["messages"][-1]["content"]
                split = "heldout" if p % 10 == 9 else "train"
                for dialog, digest in zip(pair_dialogs, digests):
                    seen.add(digest)
                    dialog["id"] = dialog["params"]["id"]
                    dialog["split"] = split
                    dialog["text_sha256"] = digest
                    dialog["humor"] = bool(dialog.get("humor"))
                    dialogs.append(dialog)
            for m in range(mixed_n):
                mixed_humor = m % 4 == 0 if category in ("memory", "update", "task", "character") else False
                for attempt in range(20):
                    rng = random.Random(f"{SEED}:mixed:{category}:{lang}:{m}:{attempt}")
                    dialog_id = f"{category}-{lang}-m{m:04d}"
                    dialog = _make_mixed(category, lang, m, rng, dialog_id, mixed_humor)
                    text = render_chat(dialog["messages"])
                    digest = _sha256_text(text)
                    if digest not in seen:
                        break
                    duplicates += 1
                else:
                    raise RuntimeError(f"could not deduplicate mixed {dialog_id}")
                seen.add(digest)
                dialog["id"] = dialog_id
                dialog["split"] = "heldout" if m % 10 == 9 else "train"
                dialog["text_sha256"] = digest
                dialog["humor"] = bool(dialog.get("humor"))
                dialog["pair_id"] = None
                dialog["pair_role"] = None
                dialogs.append(dialog)

    assert len(dialogs) == TOTAL
    assert len(seen) == TOTAL

    # Deterministic split order.
    rng = random.Random(SEED)
    train_dialogs = [d for d in dialogs if d["split"] == "train"]
    heldout_dialogs = [d for d in dialogs if d["split"] == "heldout"]
    rng.shuffle(train_dialogs)
    rng.shuffle(heldout_dialogs)

    tokenizer = Tokenizer.from_json(tokenizer_path)
    split_ids: dict[str, list[int]] = {"train": [], "heldout": []}
    split_bytes: dict[str, int] = {"train": 0, "heldout": 0}
    split_docs: dict[str, list[dict[str, Any]]] = {"train": [], "heldout": []}
    dialog_tokens: dict[str, list[int]] = {}
    dialog_texts: dict[str, str] = {}
    for dialog in train_dialogs + heldout_dialogs:
        ids, text = _validate_dialog(dialog, tokenizer)
        dialog_tokens[dialog["id"]] = ids
        dialog_texts[dialog["id"]] = text
        split_ids[dialog["split"]].extend(ids)
        split_bytes[dialog["split"]] += len(text.encode("utf-8"))
        split_docs[dialog["split"]].append(dialog)

    # Property checks from the materialised dialogs.
    memory_ok = 0
    for dialog in dialogs:
        if dialog["category"] != "memory":
            continue
        messages = dialog["messages"]
        check = dialog["check"]
        fact = check["fact"]
        fact_alt = check["fact_alt"]
        early = int(check["early_user_index"])
        question = int(check["question_index"])
        answer = int(check["answer_index"])
        assert _has_value(messages[early]["content"], fact)
        assert _has_value(messages[answer]["content"], fact)
        assert not _has_value(messages[question]["content"], fact)
        for index, message in enumerate(messages):
            if index not in (early, answer):
                assert not _has_value(message["content"], fact), (dialog["id"], index, fact)
        counter = memory_counterfactual(dialog["lang"], dialog["params"])
        assert _has_value(counter[-1]["content"], fact_alt)
        assert counter[-1]["content"] != messages[answer]["content"]
        memory_ok += 1

    update_ok = 0
    for dialog in dialogs:
        if dialog["category"] != "update":
            continue
        messages = dialog["messages"]
        check = dialog["check"]
        old, new = check["old"], check["new"]
        assert not _has_value(messages[-1]["content"], old)
        assert _has_value(messages[-1]["content"], new)
        assert not _has_value(messages[0]["content"], new)
        assert _has_value(messages[2]["content"], old)
        assert _has_value(messages[2]["content"], new)
        counter = update_counterfactual(dialog["lang"], dialog["params"])
        assert _has_value(counter[-1]["content"], check["new_alt"])
        assert counter[-1]["content"] != messages[-1]["content"]
        update_ok += 1

    task_ok = 0
    for dialog in dialogs:
        if dialog["category"] != "task":
            continue
        check = dialog["check"]
        params = dialog["params"]
        result = task_result(params)
        assert result == check["result"], dialog["id"]
        assert _has_value(dialog["messages"][-1]["content"], result)
        for value in check["required_operands"]:
            assert _has_value(dialog["messages"][0]["content"], value), (dialog["id"], value)
            assert not _has_value(dialog["messages"][-2]["content"], value), (dialog["id"], value)
        task_ok += 1

    tool_ok = 0
    for dialog in dialogs:
        if dialog["category"] != "tool":
            continue
        calls = 0
        for message in dialog["messages"]:
            if message["role"] == "assistant":
                parsed = parse_tool_call(message["content"])
                if parsed is not None:
                    name, arguments = parsed
                    assert name in TOOLS, (dialog["id"], name)
                    assert isinstance(arguments, dict)
                    calls += 1
            elif message["content"].startswith("Tool result"):
                assert re.match(r"^Tool result \(exit -?\d+\):\n", message["content"])
        assert calls == dialog["check"]["tool_calls"] >= 1
        tool_ok += 1

    # Eval-contract leak check: 32-token shingles against held-out contracts.
    eval_shingles = _load_shingles(ROOT / "data-eval-contract" / "heldout.bin", tokenizer)
    agentic_shingles = _load_shingles(ROOT / "data-agentic-special" / "heldout.bin", tokenizer)
    our_shingles = _shingles(split_ids["train"]) | _shingles(split_ids["heldout"])
    leak_eval = len(our_shingles & eval_shingles)
    leak_agentic = len(our_shingles & agentic_shingles)
    assert leak_eval == 0, f"{leak_eval} shared 32-token shingles with eval-contract"
    assert leak_agentic == 0, f"{leak_agentic} shared 32-token shingles with agentic heldout"

    # Write JSONL and bins.
    def jsonl_rows(items: list[dict[str, Any]]) -> list[str]:
        rows = []
        for dialog in items:
            row = {
                "id": dialog["id"],
                "category": dialog["category"],
                "lang": dialog["lang"],
                "split": dialog["split"],
                "template": dialog["template"],
                "register": dialog["register"],
                "register_sequence": dialog["register_sequence"],
                "pair_id": dialog.get("pair_id"),
                "pair_role": dialog.get("pair_role"),
                "humor": dialog["humor"],
                "messages": dialog["messages"],
                "params": dialog["params"],
                "check": dialog["check"],
                "text_sha256": dialog["text_sha256"],
            }
            rows.append(json.dumps(row, ensure_ascii=False))
        return rows

    train_jsonl = "\n".join(jsonl_rows(train_dialogs)) + "\n"
    heldout_jsonl = "\n".join(jsonl_rows(heldout_dialogs)) + "\n"
    (out_dir / "train.jsonl").write_text(train_jsonl, encoding="utf-8")
    (out_dir / "heldout.jsonl").write_text(heldout_jsonl, encoding="utf-8")

    split_stats: dict[str, dict[str, Any]] = {}
    for split in ("train", "heldout"):
        ids = split_ids[split]
        array = np.asarray(ids, dtype=np.uint16)
        (out_dir / f"{split}.bin").write_bytes(array.tobytes())
        mask = assistant_mask(
            np.asarray(array, dtype=np.uint16),
            assistant_ids=[ASSISTANT_ID],
            end_ids=[END_ID],
        )
        supervised = int(mask.sum())
        assert supervised > 0
        per_dialog_supervised = 0
        for dialog in split_docs[split]:
            dialog_mask = assistant_mask(
                np.asarray(dialog_tokens[dialog["id"]], dtype=np.uint16),
                assistant_ids=[ASSISTANT_ID],
                end_ids=[END_ID],
            )
            assert int(dialog_mask.sum()) > 0
            per_dialog_supervised += int(dialog_mask.sum())
        assert per_dialog_supervised == supervised
        tokens = int(array.size)
        bpt = split_bytes[split] / max(1, tokens)
        split_stats[split] = {
            "tokens": tokens,
            "supervised_tokens": supervised,
            "supervised_fraction": round(supervised / tokens, 6),
            "documents": len(split_docs[split]),
            "bytes": len(array.tobytes()),
            "bytes_per_token": round(bpt, 6),
            "sha256_tokens": _sha256_file(out_dir / f"{split}.bin"),
            "sha256_jsonl": _sha256_file(out_dir / f"{split}.jsonl"),
        }
        # Per-category source shares for check_manifest.
        by_cat: dict[str, dict[str, Any]] = {}
        for dialog in split_docs[split]:
            cat = dialog["category"]
            entry = by_cat.setdefault(cat, {"name": cat, "tokens": 0, "documents": 0})
            entry["tokens"] += len(dialog_tokens[dialog["id"]])
            entry["documents"] += 1
        sources = [
            {
                "name": entry["name"],
                "tokens": entry["tokens"],
                "documents": entry["documents"],
                "share": round(entry["tokens"] / tokens, 6),
            }
            for entry in by_cat.values()
        ]
        # Rounding shares must still sum to 1 within tolerance; fix the largest if not.
        diff = round(1.0 - sum(item["share"] for item in sources), 6)
        if abs(diff) > 0:
            sources[0]["share"] = round(sources[0]["share"] + diff, 6)
        sidecar = _sidecar(
            split=split,
            tokens=tokens,
            supervised=supervised,
            documents=len(split_docs[split]),
            bytes_per_token=bpt,
            tokenizer_sha=tokenizer_sha,
            sources=sources,
        )
        (out_dir / f"{split}.bin.json").write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")

    # Manifest.
    by_category = Counter(d["category"] for d in dialogs)
    by_lang = Counter(d["lang"] for d in dialogs)
    by_category_lang = Counter((d["category"], d["lang"]) for d in dialogs)
    by_template = Counter(d["template"] for d in dialogs)
    by_messages = Counter(len(d["messages"]) for d in dialogs)
    humor_count = sum(1 for d in dialogs if d["humor"])
    humor_by_category = Counter(d["category"] for d in dialogs if d["humor"])
    by_register = Counter(d["register"] for d in dialogs)
    by_register_category = Counter((d["category"], d["register"]) for d in dialogs)
    by_register_lang = Counter((d["lang"], d["register"]) for d in dialogs)
    humor_by_register = Counter(d["register"] for d in dialogs if d["humor"])
    mixed_sequences = Counter("->".join(d["register_sequence"]) for d in dialogs if d["register"] == "mixed")
    pair_cat = {d["pair_id"]: d["category"] for d in dialogs if d.get("pair_id")}
    pair_lang = {d["pair_id"]: d["lang"] for d in dialogs if d.get("pair_id")}
    pairs_by_category = Counter(pair_cat.values())
    pairs_by_lang = Counter(pair_lang.values())
    assert sum(by_register.values()) == len(dialogs)
    assert sum(pairs_by_category.values()) == len(pair_cat)
    assert all(v == 2 for v in Counter(d["pair_id"] for d in dialogs if d.get("pair_id")).values())
    assert 0.20 <= humor_count / len(dialogs) <= 0.30, humor_count / len(dialogs)
    files = {}
    for name in ("train.jsonl", "heldout.jsonl", "train.bin", "heldout.bin", "train.bin.json", "heldout.bin.json"):
        path = out_dir / name
        files[name] = {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    manifest = {
        "schema": "sft-multiturn-v1",
        "label": "sft-multiturn",
        "kind": "multiturn-sft",
        "created": "2026-12-22",
        "seed": SEED,
        "format": {
            "renderer": "dormouse_train.data.sft.render_chat",
            "assistant_mask": "dormouse_train.data.sft.assistant_mask",
            "protocol": "tools/agentic/protocol.py serialize_tool_call/render_tool_result",
            "dtype": "uint16",
            "turns": "user/assistant only; each turn <|role|>text<|end|>; tool result is a user turn 'Tool result (exit N):\\n...'; no system turn",
            "special_ids": {"user": USER_ID, "assistant": ASSISTANT_ID, "end": END_ID},
            "vocab_size": VOCAB_SIZE,
            "messages_min": min(by_messages),
            "messages_max": max(by_messages),
        },
        "tokenizer": {
            "path": "tokenizer32k_special.json",
            "sha256": tokenizer_sha,
            "vocab_size": VOCAB_SIZE,
        },
        "counts": {
            "dialogs": len(dialogs),
            "train_dialogs": len(train_dialogs),
            "heldout_dialogs": len(heldout_dialogs),
            "by_category": dict(sorted(by_category.items())),
            "by_lang": dict(sorted(by_lang.items())),
            "by_category_lang": {f"{c}/{l}": n for (c, l), n in sorted(by_category_lang.items())},
            "messages_histogram": {str(k): v for k, v in sorted(by_messages.items())},
            "humor_dialogs": humor_count,
            "humor_fraction": round(humor_count / len(dialogs), 4),
            "humor_by_category": dict(sorted(humor_by_category.items())),
            "humor_by_register": dict(sorted(humor_by_register.items())),
            "by_register": dict(sorted(by_register.items())),
            "by_register_fraction": {k: round(v / len(dialogs), 4) for k, v in sorted(by_register.items())},
            "by_category_register": {f"{c}/{r}": n for (c, r), n in sorted(by_register_category.items())},
            "by_lang_register": {f"{l}/{r}": n for (l, r), n in sorted(by_register_lang.items())},
            "mixed_sequences": dict(sorted(mixed_sequences.items())),
        },
        "style": {
            "voice": "smart, direct, terse, anti-AI; no preamble; mirror the user's register",
            "registers": {
                "casual": "lowercase, slang/particles, short replies; mirrors casual user",
                "neutral": "standard sentence case, terse; default",
                "formal": "polite full sentences, no slang; mirrors formal user",
                "mixed": "user switches register mid-dialog and the assistant follows per turn",
            },
            "banned_assistant_phrases": list(BANNED),
            "humor_target": "20-30% of dialogs carry a dry quip/joke",
        },
        "pairs": {
            "count": len(pair_cat),
            "dialogs": 2 * len(pair_cat),
            "by_category": dict(sorted(pairs_by_category.items())),
            "by_lang": dict(sorted(pairs_by_lang.items())),
            "example_ids": sorted(pair_cat)[:6],
            "definition": "same params/scenario rendered twice, once casual and once formal; both members share a split",
        },
        "mixed": {
            "dialogs": by_register.get("mixed", 0),
            "by_category": {c: n for (c, r), n in sorted(by_register_category.items()) if r == "mixed"},
            "sequences": dict(sorted(mixed_sequences.items())),
        },
        "templates": {
            "count": len(by_template),
            "counts": dict(sorted(by_template.items())),
            "families": {
                "memory": [f"memory/{f}" for f in MEM_ORDER],
                "update": [f"update/{f}" for f in UPDATE_FAMILIES],
                "task": [f"task/{f}" for f in TASK_FAMILIES],
                "character": [f"character/{f}" for f in CHAR_FAMILIES],
                "tool": [f"tool/{f}" for f in TOOL_FAMILIES],
                "clarify": [f"clarify/{f}" for f in CLARIFY_FAMILIES],
            },
        },
        "dedup": {
            "unique_rendered_texts": len(seen),
            "duplicates_retried": duplicates,
            "method": "sha256(render_chat(messages)) exact dedup",
        },
        "leak_check": {
            "eval_contract_32tok_shingles": leak_eval,
            "agentic_heldout_32tok_shingles": leak_agentic,
            "method": "32-token shingles of the uint16 streams, tokenizer32k_special",
        },
        "property_checks": {
            "memory_counterfactual_passed": memory_ok,
            "memory_expected": CATEGORY_COUNTS["memory"],
            "update_counterfactual_passed": update_ok,
            "update_expected": CATEGORY_COUNTS["update"],
            "task_recompute_passed": task_ok,
            "task_expected": CATEGORY_COUNTS["task"],
            "tool_protocol_passed": tool_ok,
            "tool_expected": CATEGORY_COUNTS["tool"],
        },
        "splits": split_stats,
        "tokens": split_stats["train"]["tokens"],
        "supervised_tokens": split_stats["train"]["supervised_tokens"],
        "supervised_fraction": split_stats["train"]["supervised_fraction"],
        "documents": split_stats["train"]["documents"],
        "heldout_tokens": split_stats["heldout"]["tokens"],
        "heldout_supervised_tokens": split_stats["heldout"]["supervised_tokens"],
        "heldout_documents": split_stats["heldout"]["documents"],
        "bytes_per_token": split_stats["train"]["bytes_per_token"],
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    args = parser.parse_args()
    manifest = build(args.out, args.tokenizer)
    summary = {
        "out": str(args.out),
        "dialogs": manifest["counts"]["dialogs"],
        "train": manifest["splits"]["train"],
        "heldout": manifest["splits"]["heldout"],
        "humor_fraction": manifest["counts"]["humor_fraction"],
        "leak_check": manifest["leak_check"],
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
