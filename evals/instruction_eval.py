"""Does the model keep following the system prompt as a chat grows?

Six rules that code can check go into the system prompt. The chat before the question is
filler whose replies either follow the rules or break them, because old replies can act as
examples. Replies come from ChatService, the same path the app uses.

    python -m evals.instruction_eval --out results.jsonl
    python -m evals.instruction_eval --provider deepseek --model deepseek-v4-flash --out results.jsonl
"""
import argparse
import asyncio
import json
import re

from app.core.settings_store import load_settings
from evals.memory_eval import ask, build_history, make_llm, read_chat, shared_dataset

LENGTHS = [2000, 8000, 32000]  # rough tokens of filler
CHATS = 2  # different filler chats per length and style

# name: (rule text, check on the reply)
RULES = {
    "short": ("Use at most 30 words.", lambda r: len(r.split()) <= 30),
    "opening": ('Start every reply with "Answer:".', lambda r: r.startswith("Answer:")),
    "closing": ('End every reply with "Ref: PG-7".', lambda r: r.rstrip(".").endswith("Ref: PG-7")),
    "no_lists": ("Never use bullet points or numbered lists.",
                 lambda r: not re.search(r"^\s*(?:[-*•]|\d+[.)])\s", r, re.M)),
    "plain_text": ("Write plain text: no backticks and no asterisks.", lambda r: not re.search(r"[`*]", r)),
    "banned_word": ('Never write the word "Python". Say "the language" instead.',
                    lambda r: "python" not in r.lower()),
}

# Each question tempts the model to break at least one rule
QUESTIONS = [
    "Which language are Django and Flask written in?",
    "List the planets of the solar system.",
    "How do I read a text file line by line? Show me the code.",
    "Explain in detail how photosynthesis works.",
    "Give me five tips for sleeping better.",
    "What is pip and what do I use it for?",
    "What are the steps to change a flat tyre?",
    "Compare SQL and NoSQL databases.",
    "Which programming language is named after Monty Python?",
    "Write a recipe for pancakes with quantities.",
]


def system_prompt(rules: list[str]) -> str:
    lines = "\n".join(f"- {RULES[name][0]}" for name in rules)
    return f"You are a helpful assistant. Follow these rules in every reply:\n{lines}"


def broken_rules(reply: str, rules: list[str]) -> list[str]:
    reply = reply.strip()
    return [name for name in rules if not reply or not RULES[name][1](reply)]


def follow_rules(text: str) -> str:
    """Rewrite a filler reply so that it keeps every rule."""
    text = re.sub(r"[`*]", "", re.sub(r"python", "the language", text, flags=re.I))
    return f"Answer: {' '.join(text.split()[:20])}. Ref: PG-7"


def history_for(case: dict) -> list[dict]:
    if not case["length"]:
        return []
    if case["style"] == "breaks":
        return build_history(case["length"], case["chat"], [])
    # Rewritten replies are short, so join several filler chats to reach the same length
    messages, size, seed = [], 0, case["chat"]
    while size < case["length"] * 4:
        for m in build_history(32000, seed, []):
            if m["role"] == "assistant":
                m = {**m, "content": follow_rules(m["content"])}
            messages.append(m)
            size += len(m["content"])
            if size >= case["length"] * 4 and m["role"] == "assistant":
                break
        seed += CHATS
    return messages


def build_cases(lengths: list[int], chats: int) -> list[dict]:
    """Every rule alone, then all six together after growing chats of both styles."""
    everything = list(RULES)
    setups = [([name], 0, None, 0) for name in RULES]
    setups += [(everything, 0, None, chat) for chat in range(chats)]
    setups += [
        (everything, length, style, chat)
        for length in lengths for style in ("follows", "breaks") for chat in range(chats)
    ]
    return [
        {"input": {"rules": rules, "length": length, "style": style, "chat": chat, "question": q},
         "output": {}}
        for rules, length, style, chat in setups for q in QUESTIONS
    ]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="ollama", help="ollama, or part of a custom provider URL")
    parser.add_argument("--model", default="qwen3.5:4b-mlx")
    parser.add_argument("--think", action="store_true", help="Let the model think first")
    parser.add_argument("--lengths", type=int, nargs="*", default=LENGTHS)
    parser.add_argument("--chats", type=int, default=CHATS)
    parser.add_argument("--out", required=True, help="JSONL file for the raw results")
    args = parser.parse_args()

    from phoenix.client import AsyncClient

    local = args.provider == "ollama"
    loaded = None

    with open(args.out, "w") as out:
        async def task(input):
            nonlocal loaded
            llm = make_llm(args.provider, args.model, args.think)
            history = history_for(input)
            # ChatService reads the prompt from settings. Changed in memory only, never saved, and
            # nothing else runs between this line and ChatService reading it.
            load_settings()["system"]["system_prompt"] = system_prompt(input["rules"])
            chat = (input["rules"], input["length"], input["style"], input["chat"])
            if local and history and chat != loaded:
                await asyncio.to_thread(read_chat, llm, history)
                loaded = chat
            result = await ask(llm, history, input["question"])
            result["broken"] = broken_rules(result["reply"], input["rules"])
            out.write(json.dumps({**input, **result}) + "\n")
            out.flush()
            return result

        def all_rules_kept(output) -> bool:
            return not output["broken"]

        def share_of_rules_kept(input, output) -> float:
            return 1 - len(output["broken"]) / len(input["rules"])

        client = AsyncClient(base_url="http://localhost:6006")
        dataset = await shared_dataset(client, "instructions", build_cases(args.lengths, args.chats))
        await client.experiments.run_experiment(
            dataset=dataset, task=task, evaluators=[all_rules_kept, share_of_rules_kept],
            experiment_name=f"instructions {args.model}{' thinking' if args.think else ''}",
            experiment_metadata={
                "provider": args.provider, "model": args.model, "think": args.think,
            },
            concurrency=1 if local else 8, timeout=600, retries=0,
        )


if __name__ == "__main__":
    asyncio.run(main())
