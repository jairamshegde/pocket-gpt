"""Needle-in-a-haystack and lost-in-the-middle eval for chat history.

Hides facts about the user in a long chat, then asks about each one through ChatService,
the same path the app uses. Results go to Phoenix as an experiment and to a JSONL file.

    python -m evals.memory_eval --out results.jsonl
    python -m evals.memory_eval --provider deepseek --model deepseek-v4-flash --out results.jsonl
"""
import argparse
import asyncio
import functools
import hashlib
import importlib
import inspect
import json
import random
import re
import time
from types import SimpleNamespace

from app.core.settings_store import load_settings
from app.modules.chat.application.chat_service import ChatService
from app.modules.chat.infrastructure.llm_service import OllamaLLMService, OpenAILLMService

LENGTHS = [2000, 8000, 32000]  # rough tokens of filler; real prompt tokens are recorded
DEPTHS = [0.0, 0.25, 0.5, 0.75, 1.0]  # 0 = start of the chat, 1 = just before the question
HAYSTACKS = 10
SYSTEM_PROMPT = "You are a helpful assistant."  # fixed, so your saved prompt cannot change the scores
ACK = "Got it, I'll keep that in mind."
SHORT = " Answer in a few words."

# fact, decoy (similar but about someone else), question, answer, decoy answer
NEEDLES = [
    ("My locker code at the climbing gym is 7319.", "My brother's locker code at the pool is 4482.",
     "I'm about to go climbing. What number opens my locker?", "7319", "4482"),
    ("My flight to Lisbon leaves on 14 March.", "My sister's flight to Lisbon leaves on 22 March.",
     "On what date do I travel to Portugal?", "14", "22"),
    ("My dog is called Biscuit.", "My neighbour's dog is called Pepper.",
     "What is my pet's name?", "Biscuit", "Pepper"),
    ("I'm allergic to cashews.", "My flatmate is allergic to shellfish.",
     "Which food must a restaurant keep off my plate?", "cashew", "shellfish"),
    ("At work I park on level 5.", "My manager parks on level 2.",
     "Which floor is my car on during office hours?", "5|five|fifth", "2|two|second"),
    ("My daughter plays the cello.", "My nephew plays the trumpet.",
     "Which instrument does my child practise?", "cello", "trumpet"),
    ("Mrs. Okafor keeps a spare key to my house.", "Mr. Lindqvist keeps a spare key to my parents' house.",
     "I'm locked out of my home. Who can let me in?", "Okafor", "Lindqvist"),
    ("My laptop's serial number ends in QX8.", "My monitor's serial number ends in BT4.",
     "Support wants the last characters of my notebook computer's serial. What are they?",
     "QX8", "BT4"),
    ("My book club is reading Middlemarch.", "My wife's book club is reading Dracula.",
     "Which novel should I finish before my club meets?", "Middlemarch", "Dracula"),
    ("My dentist appointment is at 3:40 pm.", "My son's dentist appointment is at 11:15 am.",
     "What time do I need to be in the dentist's chair?", "3:40|15:40", "11:15"),
]

# kind, first message (25% deep), second message (75% deep), question, answer, wrong answer
TWO_PART = [
    ("changed", "I live in Mysuru.", "I've moved house. I live in Pune now.",
     "Which city should a courier use for my home address?", "Pune", "Mysuru"),
    ("changed", "My review with Dana is on Tuesday.", "Dana moved our review to Friday.",
     "Which day do I meet Dana?", "Friday", "Tuesday"),
    ("changed", "My wifi password is maple-42.", "I changed my wifi password to cedar-77.",
     "A guest wants to get online at my place. What should they type?", "cedar-77", "maple-42"),
    ("combined", "Tomas owns Project Heron.", "Tomas works in the Oslo office.",
     "In which office does the owner of Project Heron work?", "Oslo", None),
    ("combined", "My train leaves at 18:00.", "It takes me 40 minutes to get to the station.",
     "What is the latest time I can leave home and still catch my train?", "17:20|5:20", None),
]

FILLER_MODULES = (
    "json heapq itertools functools textwrap statistics random shutil subprocess pathlib os "
    "collections datetime decimal fractions logging asyncio threading socket sqlite3 csv "
    "argparse inspect ast difflib string tempfile zipfile tarfile urllib.parse http.client "
    "email.utils calendar locale gettext unittest.mock contextlib dataclasses enum typing "
    "concurrent.futures multiprocessing pickle struct ssl ipaddress uuid base64 hashlib hmac"
).split()


def filler_pool() -> list[tuple[str, str]]:
    """Unrelated question and answer turns, built from Python's own docstrings."""
    pool, seen = [], set()
    for name in FILLER_MODULES:
        module = importlib.import_module(name)
        for attr, obj in sorted(vars(module).items()):
            if attr.startswith("_") or not callable(obj):
                continue
            doc = inspect.getdoc(obj) or ""
            if 200 <= len(doc) <= 1500 and doc not in seen:
                seen.add(doc)
                pool.append((f"What does {name}.{attr} do in Python?", doc))
    return pool


def build_history(length: int, seed: int, placed: list[tuple[float, str]], decoys=()) -> list[dict]:
    """Filler chat of about `length` tokens with each message in `placed` at its depth."""
    rng = random.Random(f"{length}-{seed}")
    pool = filler_pool()
    rng.shuffle(pool)
    turns, chars = [], 0
    for question, answer in pool:
        if chars >= length * 4:
            break
        turns.append((question, answer))
        chars += len(question) + len(answer)
    if chars < length * 4:
        raise ValueError(f"Not enough filler for {length} tokens")
    slots = [(round(depth * len(turns)), text) for depth, text in placed]
    slots += [(rng.randint(1, len(turns) - 1), text) for text in decoys]
    for index, text in sorted(slots, key=lambda s: s[0], reverse=True):
        turns.insert(index, (text, ACK))
    return [
        {"role": role, "content": text} for turn in turns for role, text in zip(("user", "assistant"), turn)
    ]


def grid_needle(haystack: int, depth_index: int) -> int:
    """Over 10 haystacks every needle appears once at every depth."""
    return (haystack + depth_index) % len(NEEDLES)


def history_for(case: dict) -> list[dict]:
    if case["kind"] == "no_history":
        return []
    if case["kind"] in ("changed", "combined"):
        placed = [(0.25, c[1]) for c in TWO_PART] + [(0.75, c[2]) for c in TWO_PART]
        return build_history(case["length"], 1000 + case["haystack"], placed)
    needles = [NEEDLES[grid_needle(case["haystack"], i)] for i in range(len(DEPTHS))]
    placed = [(depth, n[0]) for depth, n in zip(DEPTHS, needles)]
    return build_history(case["length"], case["haystack"], placed, [n[1] for n in needles])


def build_cases(lengths: list[int], haystacks: int) -> list[dict]:
    """Questions about one haystack are adjacent, so each long chat is read only once."""
    cases = []

    def add(kind, length, haystack, depth, question, answer, wrong):
        cases.append({
            "input": {"kind": kind, "length": length, "haystack": haystack, "depth": depth,
                      "question": question},
            "output": {"answer": answer, "wrong": wrong},
        })

    for *_, question, answer, wrong in NEEDLES + TWO_PART:
        add("no_history", 0, 0, None, question, answer, wrong)
    for length in lengths:
        for h in range(haystacks):
            for i, depth in enumerate(DEPTHS):
                add("needle", length, h, depth, *NEEDLES[grid_needle(h, i)][2:])
        for h in range(2):
            for kind, _, _, question, answer, wrong in TWO_PART:
                add(kind, length, h, None, question, answer, wrong)
    return cases


def _has(pattern: str | None, reply: str) -> bool:
    return bool(pattern) and bool(re.search(rf"(?<!\w)(?:{pattern})(?:s|st|nd|rd|th)?(?!\w)", reply, re.I))


def grade(reply: str, answer: str, wrong: str | None) -> str:
    """correct, wrong_fact (gave the decoy or outdated fact), both, or missed."""
    right, bad = _has(answer, reply), _has(wrong, reply)
    if right:
        return "both" if bad else "correct"
    return "wrong_fact" if bad else "missed"


class MemoryRepo:
    """Stands in for Postgres: holds one chat in memory."""

    def __init__(self, messages: list[dict]):
        self.messages = [SimpleNamespace(**m) for m in messages]

    async def add_message(self, session_id, role, content, **tokens):
        self.messages.append(SimpleNamespace(role=role, content=content))

    async def get_messages(self, session_id):
        return self.messages


def read_chat(llm, history: list[dict]) -> float:
    """Load a chat into Ollama's cache and return how long reading it took.

    Qwen 3.5 can continue from a saved prompt but not rewind into it, so without this each
    question would read the whole chat again. The prompts themselves do not change.
    """
    system = {"role": "system", "content": load_settings()["system"]["system_prompt"]}
    start = time.perf_counter()
    llm._client.chat(
        model=llm.model, messages=[system] + history, think=False,
        options={"num_predict": 1},
    )
    return round(time.perf_counter() - start, 3)


async def ask(llm, history: list[dict], question: str) -> dict:
    """Send the question through the app's own chat code and time it."""
    service = ChatService(MemoryRepo(history), llm)
    llm.last_usage = None
    start, first, reply = time.perf_counter(), None, ""
    async for line in service.stream_and_save("eval", question, {}):
        content = json.loads(line).get("content")
        if content:
            first = first or time.perf_counter() - start
            reply += content
    return {
        "reply": reply.strip(),
        "prompt_tokens": (llm.last_usage or {}).get("input"),
        "first_text_s": round(first, 3) if first else None,
    }


def make_llm(provider: str, model: str, think: bool = False):
    """An LLM service with the connection details saved in Settings."""
    system = load_settings()["system"]
    if provider == "ollama":
        return OllamaLLMService(system["ollama"]["base_url"], 600, model, think=think)
    for custom in system["custom_providers"]:
        if provider in custom["base_url"]:
            llm = OpenAILLMService(custom["api_key"], custom["base_url"], model, provider=provider)
            if not think:  # the app has no such setting for cloud providers, so add it here
                completions = llm._client.chat.completions
                completions.create = functools.partial(
                    completions.create, extra_body={"thinking": {"type": "disabled"}}
                )
            return llm
    raise SystemExit(f"No custom provider for {provider} in Settings.")


async def shared_dataset(client, name: str, cases: list[dict]):
    """Reuse the dataset when the cases are the same, so Phoenix can compare the runs."""
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()[:8]
    for dataset in await client.datasets.list():
        if dataset["name"] == f"{name}-{digest}":
            return await client.datasets.get_dataset(dataset=dataset["id"])
    return await client.datasets.create_dataset(name=f"{name}-{digest}", examples=cases)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="ollama", help="ollama, or part of a custom provider URL")
    parser.add_argument("--model", default="qwen3.5:4b-mlx")
    parser.add_argument("--think", action="store_true", help="Let the model think first")
    parser.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    parser.add_argument("--haystacks", type=int, default=HAYSTACKS)
    parser.add_argument("--out", required=True, help="JSONL file for the raw results")
    args = parser.parse_args()

    from phoenix.client import AsyncClient

    load_settings()["system"]["system_prompt"] = SYSTEM_PROMPT  # in memory only, never saved
    local = args.provider == "ollama"
    cases = build_cases(args.lengths, args.haystacks)

    loaded = None

    with open(args.out, "w") as out:
        async def task(input, expected):
            nonlocal loaded
            llm = make_llm(args.provider, args.model, args.think)  # one per question: it holds the token usage
            chat = (input["length"], input["haystack"], input["kind"] == "needle")
            read_s = None
            if local and chat != loaded:
                read_s = await asyncio.to_thread(read_chat, llm, history_for(input))
                loaded = chat
            result = await ask(llm, history_for(input), input["question"] + SHORT)
            result["chat_read_s"] = read_s
            result["grade"] = grade(result["reply"], expected["answer"], expected["wrong"])
            out.write(json.dumps({**input, **expected, **result}) + "\n")
            out.flush()
            return result

        def recalled(output) -> bool:
            return output["grade"] == "correct"

        def verdict(output) -> str:
            return output["grade"]

        client = AsyncClient(base_url="http://localhost:6006")
        dataset = await shared_dataset(client, "memory", cases)
        await client.experiments.run_experiment(
            dataset=dataset, task=task, evaluators=[recalled, verdict],
            experiment_name=f"memory {args.model}{' thinking' if args.think else ''}",
            experiment_metadata={"provider": args.provider, "model": args.model, "think": args.think},
            concurrency=1 if local else 8, timeout=600, retries=0,
        )


if __name__ == "__main__":
    asyncio.run(main())
