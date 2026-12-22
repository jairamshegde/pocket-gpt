"""Eval for the session titles the app generates after the first exchange.

Code checks the format and that only chats without a topic stay "New Chat". A judge model checks
that the title fits the chat, but it agreed poorly with human labels, so do not rely on its score.
Results go to Phoenix as an experiment and to a JSONL file.

    python -m evals.title_eval --out results.jsonl
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from openai import AsyncOpenAI

from app.core.settings_store import load_settings
from app.modules.chat.domain.entities import DEFAULT_TITLE
from app.modules.chat.infrastructure import llm_service
from evals.memory_eval import shared_dataset

CASES = Path(__file__).with_name("title_cases.jsonl")

JUDGE_PROMPT = """You check titles for a chat app's sidebar.

A good title lets the user find this chat again later: it names the actual topic, and says \
nothing false about the chat. If the chat has no topic yet (a greeting, a thank-you), a plain \
title such as "Greeting" is good, and an invented topic is bad. Ignore length and punctuation.

<chat>
User: {user}
Assistant: {assistant}
</chat>
<title>{title}</title>

Reply with JSON only: {{"reason": "<one short sentence>", "good": true or false}}"""


def format_problems(title: str) -> list[str]:
    """What breaks the '3 to 7 words, only the title' instruction. Empty means it passed."""
    if title == DEFAULT_TITLE:
        return []
    problems = []
    if not 3 <= len(title.split()) <= 7:
        problems.append("length")
    if "\n" in title:
        problems.append("line_break")
    if re.match(r"\s*(title|topic|summary)\s*:", title, re.I):
        problems.append("prefix")
    if re.search(r"^[\"'“‘*#`]|[\"'”’*`]$", title.strip()):
        problems.append("quotes_or_markdown")
    if title.strip().endswith("."):
        problems.append("full_stop")
    return problems


def parse_verdict(text: str) -> dict:
    data = json.loads(re.search(r"\{.*\}", text, re.S).group())
    if not isinstance(data.get("good"), bool):
        raise ValueError(f"Judge gave no verdict: {text!r}")
    return {"good": data["good"], "reason": str(data.get("reason", ""))}


def judge_client() -> AsyncOpenAI:
    """OpenAI, with the key saved in Settings."""
    openai = load_settings()["system"]["openai"]
    return AsyncOpenAI(api_key=openai["api_key"], base_url=openai["base_url"])


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:4b-mlx")
    parser.add_argument("--judge", default="gpt-6-luna")
    parser.add_argument("--prompt", help="Try another title prompt instead of the app's; put {chat} where the chat goes")
    parser.add_argument("--repeats", type=int, default=1)  # Ollama titles use temperature 0
    parser.add_argument("--out", required=True, help="JSONL file for the raw results")
    args = parser.parse_args()

    from phoenix.client import AsyncClient

    if args.prompt:
        if "{chat}" not in args.prompt:
            parser.error("--prompt needs {chat} where the chat goes")
        llm_service.TITLE_PROMPT = args.prompt
    ollama = load_settings()["system"]["ollama"]
    llm = llm_service.OllamaLLMService(ollama["base_url"], 120, args.model, think=False)
    judge = judge_client()

    async def ask_judge(input, title) -> dict:
        response = await judge.chat.completions.create(
            model=args.judge,  # gpt-6-luna only accepts the default temperature
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(**input, title=title)}],
        )
        return parse_verdict(response.choices[0].message.content)

    async def task(input):
        messages = [
            {"role": "user", "content": input["user"]},
            {"role": "assistant", "content": input["assistant"]},
        ]
        title = await llm.generate_title(messages)
        untitled = title == DEFAULT_TITLE
        topic_ok = untitled == (input["kind"] == "vague")
        if untitled:  # nothing for the judge to read
            verdict = {"good": topic_ok, "reason": "Left untitled, checked by code"}
        else:
            verdict = await ask_judge(input, title)
        result = {"title": title, "problems": format_problems(title), "topic_ok": topic_ok, **verdict}
        out.write(json.dumps({**input, **result}, ensure_ascii=False) + "\n")
        out.flush()
        return result

    def format_ok(output) -> bool:
        return not output["problems"]

    def waits_for_topic(output) -> bool:
        return output["topic_ok"]

    def fits_chat(output) -> dict:
        return {"score": float(output["good"]), "label": "good" if output["good"] else "bad",
                "explanation": output["reason"]}

    examples = [
        {"input": json.loads(line), "output": {}} for line in CASES.read_text().splitlines()
    ]
    with open(args.out, "w") as out:
        client = AsyncClient(base_url="http://localhost:6006")
        dataset = await shared_dataset(client, "titles", examples)
        await client.experiments.run_experiment(
            dataset=dataset, task=task, evaluators=[format_ok, waits_for_topic, fits_chat],
            experiment_name=f"titles {args.model}",
            experiment_metadata={
                "model": args.model, "judge": args.judge,
                "prompt": llm_service.TITLE_PROMPT,
            },
            concurrency=4, repetitions=args.repeats, timeout=120,
        )


if __name__ == "__main__":
    asyncio.run(main())
