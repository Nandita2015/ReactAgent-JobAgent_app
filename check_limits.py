"""Shows your current Groq rate-limit status using one tiny request (under 100 tokens).   Run:  python check_limits.py"""
import os
import sys

import requests
from dotenv import load_dotenv

from jobagent.agent import explain_error, redact

load_dotenv()
key = os.environ.get("GROQ_API_KEY")
if not key:
    sys.exit("GROQ_API_KEY is not set. Add it to your .env file first.")
model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

resp = requests.post("https://api.groq.com/openai/v1/chat/completions",
                     headers={"Authorization": f"Bearer {key}"},
                     json={"model": model, "messages": [{"role": "user", "content": "Say OK"}], "max_tokens": 16}, timeout=60)
h = resp.headers
print(f"Model: {model}   HTTP status: {resp.status_code}")


def show(label, *names):
    vals = [h.get(n) for n in names]
    if any(v is not None for v in vals):
        print(f"  {label}: {vals[1]} left of {vals[0]} (resets in {vals[2]})")


if resp.status_code == 200:
    print("Groq accepted the request, so you are not blocked right now.")
    show("Requests per day", "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests")
    show("Tokens per minute", "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")
    print("The daily token limit is not shown in these headers. If runs still fail while the numbers above look healthy, look at the error text the app shows.")
elif resp.status_code == 429:
    print("Blocked by a rate limit:")
    print(" ", explain_error(Exception(f"Error code: 429 - {resp.text}")))
    if h.get("retry-after"):
        print(f"  Retry-After header: {h['retry-after']} seconds")
    show("Requests per day", "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-reset-requests")
    show("Tokens per minute", "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")
    print("Details:", redact(resp.text)[:500])
else:
    print("Unexpected response (401 = wrong key, 404 = model not available to your key):")
    print(" ", redact(resp.text)[:500])
