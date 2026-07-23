# """Groq LLM wrapper, implemented with httpx.AsyncClient directly against
# Groq's OpenAI-compatible REST API. Design decision: we avoid the sync groq
# SDK's streaming iterator so nothing blocks the event loop — the whole call
# chain (ingest embeddings aside) is genuinely async, no run_in_threadpool
# needed here.
# """
# import json
# import os
# from typing import AsyncGenerator

# import httpx
# from dotenv import load_dotenv

# load_dotenv()

# GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
# GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# if not GROQ_API_KEY and not os.getenv("MOCK_LLM", "false").lower() == "true":
#     import logging
#     logging.getLogger("docustream").warning(
#         "GROQ_API_KEY is empty. Check that .env exists in the project root and is filled in."
#     )

# MOCK_MODE = os.getenv("MOCK_LLM", "false").lower() == "true"

# def _headers() -> dict:
#     return {
#         "Authorization": f"Bearer {GROQ_API_KEY}",
#         "Content-Type": "application/json",
#     }


# def _build_context(chunks: list[str]) -> str:
#     return "\n\n---\n\n".join(chunks)


# async def stream_answer(question: str, context_chunks: list[str]) -> AsyncGenerator[str, None]:
#     """Yields answer text incrementally, token-by-token as Groq streams it."""
#     if MOCK_MODE:
#         for word in f"[MOCK ANSWER] Based on the document, here's a placeholder response to: {question}".split():
#             yield word + " "
#         return

#     system_prompt = (
#         "You are a helpful assistant answering questions about a document. "
#         "Use ONLY the provided context. If the answer isn't in the context, say so."
#     )
#     user_prompt = f"Context:\n{_build_context(context_chunks)}\n\nQuestion: {question}"

#     payload = {
#         "model": GROQ_MODEL,
#         "messages": [
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt},
#         ],
#         "stream": True,
#         "temperature": 0.2,
#     }

#     async with httpx.AsyncClient(timeout=60) as client:
#         async with client.stream("POST", GROQ_API_URL, headers=_headers(), json=payload) as response:
#             response.raise_for_status()
#             async for line in response.aiter_lines():
#                 if not line or not line.startswith("data: "):
#                     continue
#                 data = line[len("data: "):]
#                 if data.strip() == "[DONE]":
#                     break
#                 try:
#                     parsed = json.loads(data)
#                     delta = parsed["choices"][0]["delta"].get("content")
#                     if delta:
#                         yield delta
#                 except (json.JSONDecodeError, KeyError, IndexError):
#                     continue


# async def generate_json(prompt: str, retries: int = 1) -> str:
#     """Single non-streaming completion, asked to return JSON only.
#     Returns raw text — caller is responsible for parsing/validating/repairing."""
#     if MOCK_MODE:
#         return json.dumps({
#             "title": "Mock Document",
#             "document_type": "other",
#             "key_entities": ["mock entity"],
#             "one_line_summary": "This is a mocked summary because MOCK_LLM=true.",
#         })

#     payload = {
#         "model": GROQ_MODEL,
#         "messages": [
#             {"role": "system", "content": "You respond with ONLY valid JSON. No markdown fences, no prose."},
#             {"role": "user", "content": prompt},
#         ],
#         "temperature": 0,
#     }

#     last_error: Exception | None = None
#     async with httpx.AsyncClient(timeout=60) as client:
#         for attempt in range(retries + 1):
#             try:
#                 response = await client.post(GROQ_API_URL, headers=_headers(), json=payload)
#                 response.raise_for_status()
#                 content = response.json()["choices"][0]["message"]["content"]
#                 return content
#             except Exception as e:  # noqa: BLE001 - retry loop, re-raised below
#                 last_error = e
#                 continue
#     raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last_error}")


















































"""
Groq LLM wrapper using httpx.AsyncClient directly against
Groq's OpenAI-compatible REST API.
"""

import json
import os
from pathlib import Path
from typing import AsyncGenerator

import httpx
from dotenv import load_dotenv


# ---------------------------------------------------------
# Load .env explicitly from project root
# ---------------------------------------------------------

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

load_dotenv(ENV_FILE)


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    ""
)


# Debug (remove after fixing)
print("ENV FILE:", ENV_FILE)
print("ENV EXISTS:", ENV_FILE.exists())
print("GROQ KEY LOADED:", bool(GROQ_API_KEY))
print("GROQ KEY LENGTH:", len(GROQ_API_KEY))


if not GROQ_API_KEY and os.getenv("MOCK_LLM", "false").lower() != "true":
    import logging

    logging.getLogger("docustream").warning(
        "GROQ_API_KEY is empty. Check your .env file."
    )


MOCK_MODE = (
    os.getenv("MOCK_LLM", "false").lower()
    == "true"
)


def _headers() -> dict:
    """
    Build Groq request headers.
    """

    key = os.getenv("GROQ_API_KEY", GROQ_API_KEY)

    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }



def _build_context(chunks: list[str]) -> str:
    return "\n\n---\n\n".join(chunks)



async def stream_answer(
    question: str,
    context_chunks: list[str]
) -> AsyncGenerator[str, None]:
    """
    Streams answer tokens from Groq.
    """

    if MOCK_MODE:
        text = (
            "[MOCK ANSWER] "
            f"Based on the document: {question}"
        )

        for word in text.split():
            yield word + " "

        return


    system_prompt = (
        "You are a helpful assistant answering questions about a document. "
        "Use ONLY the provided context. "
        "If the answer is not present, say so."
    )


    user_prompt = (
        f"Context:\n{_build_context(context_chunks)}"
        f"\n\nQuestion: {question}"
    )


    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "stream": True,
        "temperature": 0.2,
    }


    async with httpx.AsyncClient(timeout=60) as client:

        async with client.stream(
            "POST",
            GROQ_API_URL,
            headers=_headers(),
            json=payload,
        ) as response:

            response.raise_for_status()


            async for line in response.aiter_lines():

                if not line.startswith("data: "):
                    continue


                data = line[6:]


                if data.strip() == "[DONE]":
                    break


                try:
                    parsed = json.loads(data)

                    delta = (
                        parsed["choices"][0]
                        ["delta"]
                        .get("content")
                    )

                    if delta:
                        yield delta


                except (
                    json.JSONDecodeError,
                    KeyError,
                    IndexError,
                ):
                    continue





async def generate_json(
    prompt: str,
    retries: int = 1
) -> str:
    """
    Generate JSON-only response from Groq.
    """


    if MOCK_MODE:
        return json.dumps(
            {
                "title": "Mock Document",
                "document_type": "other",
                "key_entities": [
                    "mock entity"
                ],
                "one_line_summary":
                    "Mock response because MOCK_LLM=true.",
            }
        )


    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "system",
                "content":
                    "Return ONLY valid JSON. "
                    "No markdown and no explanation.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0,
    }


    last_error = None


    async with httpx.AsyncClient(timeout=60) as client:

        for _ in range(retries + 1):

            try:

                response = await client.post(
                    GROQ_API_URL,
                    headers=_headers(),
                    json=payload,
                )

                response.raise_for_status()


                data = response.json()


                return (
                    data["choices"][0]
                    ["message"]
                    ["content"]
                )


            except Exception as e:
                last_error = e


    raise RuntimeError(
        f"LLM call failed after {retries + 1} attempts: {last_error}"
    )
