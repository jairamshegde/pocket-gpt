"""Eval for the session titles the app generates after the first exchange.

Code checks the format, a judge model checks that the title fits the chat. Results go to
Phoenix as an experiment and to a JSONL file.

    python -m evals.title_eval --out results.jsonl
"""
import argparse
import asyncio
import json
import re
from pathlib import Path

from openai import AsyncOpenAI

from app.core.settings_store import load_settings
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
    """What breaks the '3 to 5 words, only the title' instruction. Empty means it passed."""
    problems = []
    if not 3 <= len(title.split()) <= 5:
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
    """DeepSeek, with the key saved in Settings."""
    for provider in load_settings()["system"]["custom_providers"]:
        if "deepseek" in provider["base_url"]:
            return AsyncOpenAI(api_key=provider["api_key"], base_url=provider["base_url"])
    raise SystemExit("Add DeepSeek as a custom provider in Settings to use the judge.")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:4b-mlx")
    parser.add_argument("--judge", default="deepseek-v4-pro")
    parser.add_argument("--prompt", help="Try another title prompt instead of the app's")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True, help="JSONL file for the raw results")
    args = parser.parse_args()

    from phoenix.client import AsyncClient

    if args.prompt:
        llm_service.TITLE_PROMPT = {"role": "user", "content": args.prompt}
    ollama = load_settings()["system"]["ollama"]
    llm = llm_service.OllamaLLMService(ollama["base_url"], 120, args.model, think=False)
    judge = judge_client()

    async def task(input):
        messages = [
            {"role": "user", "content": input["user"]},
            {"role": "assistant", "content": input["assistant"]},
        ]
        title = await llm.generate_title(messages)
        response = await judge.chat.completions.create(
            model=args.judge, temperature=0,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(**input, title=title)}],
        )
        verdict = parse_verdict(response.choices[0].message.content)
        result = {"title": title, "problems": format_problems(title), **verdict}
        out.write(json.dumps({**input, **result}, ensure_ascii=False) + "\n")
        out.flush()
        return result

    def format_ok(output) -> bool:
        return not output["problems"]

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
            dataset=dataset, task=task, evaluators=[format_ok, fits_chat],
            experiment_name=f"titles {args.model}",
            experiment_metadata={
                "model": args.model, "judge": args.judge,
                "prompt": llm_service.TITLE_PROMPT["content"],
            },
            concurrency=4, repetitions=args.repeats, timeout=120,
        )


if __name__ == "__main__":
    asyncio.run(main())
