# Pocket GPT

> One command and BYOK, your assistant is ready.

Pocket GPT is a self-hosted chat app for people who want to use their own model and see what each call does. Point it at a local Ollama model, an OpenAI-compatible API or Anthropic, and chat from a single-page web UI. Every message is traced, so when a reply is slow or wrong you can open the exact prompt, tokens, latency and error behind it.

![Six steps of a chat, with the chat on the left and the matching Phoenix trace on the right](assets/chat-to-trace.gif)



## Architecture

![Architecture: the browser calls FastAPI and ChatService, which streams from an LLM provider and saves to PostgreSQL. Spans go to Arize Phoenix and JSON logs go to stdout, linked by trace_id](assets/architecture.svg)

The backend uses a hexagonal (ports and adapters) layout, so providers and storage can change without touching the chat logic.

```
app/modules/chat/
├── domain/          entities and domain errors, no framework code
├── application/     ChatService and the ports it depends on
├── infrastructure/  SQLAlchemy repository, LLM provider adapters
└── presentation/    FastAPI routes and Pydantic schemas
```

Settings (system prompt, providers, keys) live in a local `settings.json`, managed through `/api/settings`.

## Measured results

| What | Median | Range | How |
|---|---|---|---|
| Time to first text | 0.82 s | 0.57–2.94 s | 12 chats through the API, DeepSeek `deepseek-v4-flash` |
| Full reply | 1.39 s | 1.16–3.45 s | same 12 chats, median 200 output tokens |
| Added by tracing | 2.7 ms per turn | | 11.7 ms without, 14.4 ms with; 200-chunk reply from a local stub, 120 turns each |



## Quick start

Needs Python 3.12 and Docker. For local models, install [Ollama](https://ollama.com) and pull a model, e.g. `ollama pull gemma3:1b-it-fp16`.

From the cloned repo:

```bash
pip install -r requirements.txt
docker compose up -d                                  # Postgres and Phoenix
uvicorn app.main:app --host 127.0.0.1 --reload
```

| Step | Open | Do this |
|---|---|---|
| 1. Choose a model | http://127.0.0.1:8000 | Go to **Settings** and enable a provider. Cloud providers need an API key. |
| 2. Chat | http://127.0.0.1:8000 | Send your first message. |
| 3. See the trace | http://localhost:6006 | Pick the `pocket-gpt` project. |

## Observability

[Arize Phoenix](https://github.com/Arize-ai/phoenix) stores the traces. Each message you send becomes one trace:

```
chat_turn                 session id, your message, the reply, provider, model
└── ollama.chat           (or ChatCompletion / messages.stream for OpenAI / Anthropic)
                          full prompt, reply, token counts, latency, errors
```

| You do this | Phoenix records |
|---|---|
| Send a message | A `chat_turn` trace, a few seconds after the reply ends |
| Send a message while the chat is still called "New Chat" | A separate `generate_title` trace |
| Press Stop | `stream.stopped = true` on `chat_turn` |
| Hit a provider error | An error status and the exception on the trace |

The server also writes JSON logs, and each LLM call line carries the `trace_id` of its Phoenix trace. Logs never contain message text or API keys, and the app keeps working if Phoenix is down.

## Evals

Tracing shows what happened in one chat. The evals in `evals/` show how often something goes wrong. They run the app's own chat code and save each run to Phoenix, so models can be compared question by question.

| Eval | Question | Qwen 3.5 4B (local) | DeepSeek V4 Flash |
|---|---|---|---|
| `memory_eval` | Does it recall a fact from earlier in a chat of up to 32k tokens? | 67% | 84% |
| `instruction_eval` | Does it keep six system prompt rules with no history, then after 32k tokens? | 60%, then 20% | 85%, then 88% |
| `title_eval` | Is the title 3 to 7 clean words? Does a chat with no topic stay "New Chat"? | 90%, 100% | not run |

Thinking was off for both models. Three findings:

- **Lost in the middle:** DeepSeek recalled 95% of facts from the start of a chat, 98% from the end and 78% from the middle. With thinking on, it recalled 149 of 150.
- **A real bug:** a chat that only said "hi" was titled "Python Learning Help", because the title request included the system prompt. That happened in 15 of 90 test titles, and in none after the fix.
- **A better title rule:** labelling 40 titles by hand showed that generic titles are hard to find again later. Titles now say what the chat is about and what I wanted. In a blind comparison I preferred the new title in 10 of 14 pairs.

The scores in the table all come from code. `title_eval` also asks a judge model whether the title fits the chat, but on 20 new titles it agreed with my own labels on only 11 to 13, barely better than always saying "good", so its score is left out.

```bash
pip install -r evals/requirements.txt
docker compose up -d phoenix
python -m evals.memory_eval --lengths 2000 --haystacks 2 --out results.jsonl   # short run, about a minute
```

## What I learned

- **Hidden thinking looks like a broken app.** Qwen 3.5 wrote 2,116 thinking tokens before answering a two-sentence question, so the first text took 55.6 s. With thinking off it took 1.8 s. It is now off by default, with a switch in Settings.
- **A Stop is not an error.** Cancelling a stream raises an exception, which would mark the trace as failed. `chat_turn` records it as `stream.stopped` instead, so real failures stand out.
- **Logs and traces should hold different things.** Prompts and replies go only to Phoenix. Logs keep metadata and the `trace_id` that leads back to the full trace.
- **Bring-your-own-key needs care on reads too.** The settings API used to return every key in plain text. It now sends a masked value, and saving that masked value back keeps the stored key.

## Features

- Streaming replies, with a Stop button that cuts a reply off mid-stream
- Sessions: create, rename, delete, and titles generated by the model once the chat has a topic
- Bring your own provider: Ollama, OpenAI, Anthropic, or any OpenAI-compatible endpoint, switched from the Settings page
- Token counts stored per message

## API keys

Keys you enter in Settings are saved to `settings.json` on your machine (gitignored, readable only by your user). The API never sends a key back: the Settings page shows a masked value such as `••••a1b2`. To replace a key, type the new one; leaving the field as is keeps the stored key.

The server has no login. Keep it bound to `127.0.0.1` and don't expose the port to a network you don't trust.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
