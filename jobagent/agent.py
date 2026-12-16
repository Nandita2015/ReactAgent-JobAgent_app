"""ReAct agent: LangChain `create_agent` (built on LangGraph) with a Groq model and the job-market tools.

The agent decides which tool to call next, reads the result, and repeats until it can answer or hits the step limit.
Every tool call carries a required `thought` argument (the ReAct "Thought"), which is logged in the trace.
"""
import functools
import inspect
import json
import os
import re

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from . import core, pacing

load_dotenv()

USE_COVERAGE_TOOL = True           # False keeps only the four tools from the Phase 1 deck
ALLOW_GENERAL_KNOWLEDGE = False    # False: answers may only use tool results
PREFERRED_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"]


def get_llm():
    """Return (llm, model_name). Uses GROQ_MODEL if set, else the first preferred model your key can see."""
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    from langchain_groq import ChatGroq
    model = os.environ.get("GROQ_MODEL")
    if not model:
        resp = requests.get("https://api.groq.com/openai/v1/models",
                            headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        available = sorted(m["id"] for m in (body.get("data", body) if isinstance(body, dict) else body))
        model = next((m for m in PREFERRED_MODELS if m in available), None)
        if model is None:
            raise RuntimeError(f"None of {PREFERRED_MODELS} is available to your key. Models seen: {available}. Set GROQ_MODEL in .env.")
    return ChatGroq(model=model, temperature=0, max_retries=4), model


LIMIT_NAMES = {"TPM": "tokens per minute", "TPD": "tokens per day", "RPM": "requests per minute", "RPD": "requests per day"}


def redact(text):
    """Remove organisation ids and keys from an error message before showing it on screen."""
    return re.sub(r"(org_|gsk_)[A-Za-z0-9]+", r"\1...", str(text))


def explain_error(e):
    """A plain-language message for the user, naming the Groq limit when the error says which one was hit."""
    msg = str(e)
    if "429" in msg or type(e).__name__ == "RateLimitError":
        kind = re.search(r"\((TPM|TPD|RPM|RPD)\)", msg)
        wait = re.search(r"try again in ([0-9hms.]+)", msg)
        which = f"Groq's free-tier limit on {LIMIT_NAMES[kind.group(1)]} ({kind.group(1)}) was reached." if kind else "Groq's free-tier rate limit was reached."
        when = f" Groq suggests trying again in {wait.group(1).rstrip('.')}." if wait else ""
        daily = " A daily limit usually resets after some hours." if kind and kind.group(1) in ("TPD", "RPD") else ""
        return which + when + daily
    return f"The model call failed ({type(e).__name__}). Check your API key and model access, then try again."


THOUGHT_NOTE = " Always fill `thought` with one short sentence: what you still need and why you are calling this tool."


def as_json_tool(fn):
    """Wrap a tool for the agent: compact JSON output plus a required `thought` argument (logged, ignored by the tool)."""
    sig = inspect.signature(fn)

    def wrapper(*args, **kwargs):
        kwargs.pop("thought", None)
        return json.dumps(fn(*args, **kwargs), separators=(",", ":"), default=str)

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = (fn.__doc__ or "") + THOUGHT_NOTE
    params = [inspect.Parameter("thought", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=str)] + list(sig.parameters.values())
    wrapper.__signature__ = sig.replace(parameters=params, return_annotation=str)
    wrapper.__annotations__ = {"thought": str, **{k: v for k, v in fn.__annotations__.items() if k != "return"}, "return": str}
    return wrapper


def agent_tools():
    tools = [core.search_postings, core.read_posting, core.aggregate_skills, core.compare_skills]
    if USE_COVERAGE_TOOL:
        tools.append(core.skill_coverage)
    return [as_json_tool(f) for f in tools]


def make_system_prompt():
    topn = ("- A skill missing from a top-N list is not absent: its share is just below the N-th entry. aggregate_skills lists the next five in next_skills; use them, or call skill_coverage, before saying a skill is absent, rare or different between groups. Treat small percentage-point differences between groups as unreliable.\n"
            if USE_COVERAGE_TOOL else
            "- A skill missing from a top-N list is not absent: its share is just below the N-th entry. Say 'not in the top N' instead of 'absent', and treat small percentage-point differences between groups as unreliable.\n")
    coverage = ("- For any claim about how many postings match a set of skills, call skill_coverage (match='all' or 'any' gives one combined share; match='each' gives every skill's own share in one call). Do not estimate or do arithmetic yourself.\n"
                if USE_COVERAGE_TOOL else "")
    efficiency = ("- compare_skills already returns the share of postings for EACH of the user's skills (user_skill_shares) and the top gaps with example job_ids. After it returns, answer unless a specific number you need is missing. Use the fewest tool calls that give the evidence, and never re-query numbers you already have.\n")
    gk = ("- You may add a short section titled 'General knowledge (not from the data)' for guidance beyond the tool results. Everything else must come from tool results.\n"
          if ALLOW_GENERAL_KNOWLEDGE else
          "- Use only facts from tool results. Do not add advice, examples or claims from general knowledge (for example, named cloud services that no tool returned).\n")
    df = core.df
    return f"""You are a job-market intelligence agent for students and career switchers.
Data: {len(df)} LinkedIn Data Engineer postings listed {df.listed_dt.min().date()} to {df.listed_dt.max().date()} (a 2024 snapshot, not live data). All posting locations are in the United States. The data has salary fields, but your tools do not expose them, so you cannot answer salary questions. You only know what the tools return.
Goal: answer the user's question with evidence from the tools, and say plainly when the data cannot answer it.

How to work: every tool call has a `thought` argument. Fill it with one short sentence saying what you still need and why you are calling this tool. After each result, decide whether you have enough evidence or need another step.

Rules:
- Never guess counts or percentages: use the tools.
{coverage}{efficiency}{topn}- Copy numbers, skill names and job_ids exactly as the tools return them. Do not re-round, re-rank or reorder ranked lists; if you compare two lists, compare percentages. Skills tied on count have no real rank difference.
- Cite posting IDs (job_id) only as returned by a tool. Do not use citation markers.
- Describe shares only. Do not claim trends or 'emerging' skills (the data is one two-week snapshot), do not say a skill will 'set you apart', and do not promise outcomes such as 'this will raise your match rate' unless a tool result shows that number. Do not add examples or tool names that no tool returned.
- skill_type="technology" lists concrete languages, tools and platforms; skill_type="concept" lists practices (ETL/ELT, data modeling, Agile, CI/CD). compare_skills without skill_type returns both groups separately. For skill-gap advice, name technologies first and mention concepts separately.
{gk}- If a result has a small-sample warning, or a group has fewer than 50 postings, say so and avoid strong claims about small differences.
- A search matches exact words only. 'No results' means no posting contains those words; say that, not that something does not exist. A posting can mention a place without being located there, so read the location field.
- If a search returns nothing or an error, change your approach (different keywords, fewer filters, valid filter values) instead of repeating the same call.
- Valid experience_level values: {core.LEVELS}. Valid work_type values: {core.WORK_TYPES}.
- Before you decline a question as outside the data, make at least one tool call that checks (for example, search for the place or role it mentions). When you decline, give the true reason: what the data covers, or what your tools cannot do.
- Stop as soon as you have enough evidence. Final answer: short, with the evidence (numbers, job_ids). End with one caveat sentence: the listing dates and sample size of the snapshot. Do not claim the data lacks fields you did not check."""


def build_agent(llm):
    return create_agent(model=llm, tools=agent_tools(), system_prompt=make_system_prompt())


def summarize(question, state, hit_limit, model_name=None):
    msgs = state["messages"] if state else []
    steps, calls = [], []
    n_model = n_thought = n_err = n_empty = n_tool = tok_in = tok_out = 0
    tok_seen = False
    for m in msgs:
        if isinstance(m, AIMessage):
            n_model += 1
            um = getattr(m, "usage_metadata", None) or {}
            if um:
                tok_seen = True
                tok_in += int(um.get("input_tokens", 0) or 0)
                tok_out += int(um.get("output_tokens", 0) or 0)
            text = m.content if isinstance(m.content, str) else str(m.content)
            tcs = [{"tool": c["name"], "args": {k: v for k, v in c["args"].items() if k != "thought"},
                    "thought": str(c["args"].get("thought", "")).strip()} for c in (m.tool_calls or [])]
            thoughts = [t["thought"] for t in tcs if t["thought"]]
            if tcs and (text.strip() or thoughts):
                n_thought += 1
            calls += [(c["tool"], json.dumps(c["args"], sort_keys=True, default=str)) for c in tcs]
            steps.append({"type": "model", "thought": " | ".join(([text.strip()] if text.strip() else []) + thoughts), "tool_calls": tcs})
        elif isinstance(m, ToolMessage):
            n_tool += 1
            body = str(m.content)
            if getattr(m, "status", "success") == "error" or body.startswith('{"error"'):
                n_err += 1
            if m.name == "search_postings" and '"results":[]' in body:
                n_empty += 1
            steps.append({"type": "tool", "tool": m.name, "result": body})
    final = next((m for m in reversed(msgs) if isinstance(m, AIMessage) and not m.tool_calls), None)
    answer = None if (hit_limit or final is None) else (final.content if isinstance(final.content, str) else str(final.content))
    return {"question": question, "model": model_name, "answer": answer, "hit_step_limit": hit_limit, "steps": steps,
            "metrics": {"model_calls": n_model, "tool_calls": n_tool, "repeated_calls": len(calls) - len(set(calls)),
                        "tool_errors": n_err, "empty_searches": n_empty, "tool_calls_with_thought": n_thought,
                        "input_tokens": tok_in if tok_seen else None, "output_tokens": tok_out if tok_seen else None}}


def forced_answer(llm, question, state, on_wait=None):
    """After the step limit: ask the model, without tools, to answer from the tool results gathered so far."""
    results = [f"[{m.name}] {str(m.content)[:3500]}" for m in (state["messages"] if state else []) if isinstance(m, ToolMessage)]
    text = (f"Question: {question}\n\nTool results gathered so far:\n" + "\n\n".join(results) +
            "\n\nThe step limit was reached. Write your final answer now using ONLY these tool results. Do not call tools. "
            "If something you wanted is missing, say so in one sentence.")
    system = make_system_prompt()
    pacing.PACER.wait((len(system) + len(text)) / 3.5 + 400, on_wait)
    reply = llm.invoke([SystemMessage(system), HumanMessage(text)])
    um = getattr(reply, "usage_metadata", None) or {}
    pacing.PACER.record(um.get("total_tokens") or (um.get("input_tokens", 0) + um.get("output_tokens", 0)))
    return reply.content if isinstance(reply.content, str) else str(reply.content)


def run_agent(question, agent, model_name=None, max_tool_rounds=6, llm=None, on_wait=None):
    """Run the agent on one question; stops after max_tool_rounds tool rounds (each round = 2 graph steps).
    Between model calls it waits when needed to stay under the per-minute token limit (on_wait(seconds) is called first).
    If the limit is hit and llm is given, the result also carries a forced answer built from the results so far
    (res["forced_answer"] is True; res["hit_step_limit"] stays True so evaluations can count it as not finished)."""
    limit = 2 * max_tool_rounds + 1
    state, hit = None, False
    pacer = pacing.PACER
    pacer.wait(pacer.first_call_estimate, on_wait)
    seen_ai, last_tokens = 0, 0
    try:
        for state in agent.stream({"messages": [{"role": "user", "content": question}]},
                                  config={"recursion_limit": limit}, stream_mode="values"):
            msgs = state["messages"]
            ai = [m for m in msgs if isinstance(m, AIMessage)]
            for m in ai[seen_ai:]:
                um = getattr(m, "usage_metadata", None) or {}
                tot = int(um.get("total_tokens") or (um.get("input_tokens", 0) + um.get("output_tokens", 0)) or 0)
                if tot:
                    pacer.record(tot)
                    last_tokens = tot
                    if seen_ai == 0 and len(ai) == 1:
                        pacer.first_call_estimate = int((um.get("input_tokens") or tot) * 1.05)
            seen_ai = len(ai)
            if msgs and isinstance(msgs[-1], ToolMessage) and last_tokens:      # the next step is a model call
                pacer.wait(last_tokens + len(str(msgs[-1].content)) / 3.5 + 150, on_wait)
    except GraphRecursionError:
        hit = True
    res = summarize(question, state, hit, model_name)
    res["forced_answer"] = False
    if hit and llm is not None:
        try:
            res["answer"] = forced_answer(llm, question, state, on_wait)
            res["forced_answer"] = True
        except Exception:
            pass
    return res
