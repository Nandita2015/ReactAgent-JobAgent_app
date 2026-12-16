"""Streamlit front end for the Job Market Intelligence Agent.  Run:  python -m streamlit run app.py"""
import json
import os

import pandas as pd
import streamlit as st

from jobagent import agent, core, demo, glossary, resume, store

st.set_page_config(page_title="Job Market Intelligence Agent", page_icon="🧭", layout="wide")

LEVEL_OPTIONS = ["Any level"] + [lvl for lvl in core.LEVELS if lvl != "Not listed"]
ALL_SKILLS = sorted(core.SKILLS)
EXAMPLES = demo.EXAMPLES


@st.cache_resource(show_spinner="Starting the agent...")
def load_agent():
    llm, model = agent.get_llm()
    return agent.build_agent(llm), model, llm


def run_question(question, result_key, extra=None, force_live=False):
    key = store.make_key(question, extra)
    if use_saved and not force_live:
        rec = store.load().get(key)
        if rec:                                    # replay from disk: no model call, not even the model-list request
            st.session_state[result_key] = {**rec["result"], "replayed": True, "saved_at": rec["saved_at"], "_extra": extra}
            return
    if offline:
        st.session_state[result_key] = {"error": "Demo mode is on and there is no saved result for this input, so nothing was sent to Groq. "
                                                 "Saved results match on the exact skills, target level and question; see the list under Saved results in the sidebar. "
                                                 "Turn demo mode off to run it live (this uses your Groq quota)."}
        return
    try:
        ag, model, llm = load_agent()
    except Exception as e:
        st.session_state[result_key] = {"error": f"Could not start the agent: {e}"}
        return
    notice = st.empty()
    try:
        with st.spinner("The agent is working through the postings..."):
            res = agent.run_agent(question, ag, model, llm=llm,
                                  on_wait=lambda s: notice.info(f"Pausing about {int(s) + 1} seconds to stay within Groq's free per-minute token limit..."))
            if extra:
                res.update(extra)
            if res["answer"] and not res["hit_step_limit"]:      # only clean, finished runs are worth replaying
                store.save(key, question, res)
            st.session_state[result_key] = {**res, "replayed": False, "_extra": extra}
    except Exception as e:
        st.session_state[result_key] = {"error": agent.explain_error(e), "details": agent.redact(e)[:700]}
    notice.empty()


def render(result_key):
    """The agent's written answer, its size, and (collapsed) how it got there."""
    res = st.session_state.get(result_key)
    if not res:
        return
    top = st.container()
    if res.get("replayed") and "error" not in res:
        if st.button("Run live instead", key=f"live_{result_key}", disabled=offline,
                     help="Ask Groq again for this input (uses your quota) and replace the saved result."):
            run_question(res["question"], result_key, extra=res.get("_extra"), force_live=True)
            res = st.session_state.get(result_key)
    with top:
        if res.get("replayed"):
            st.caption(f"Saved result from {res['saved_at'][:16].replace('T', ' ')} · no Groq call was made")
    if "error" in res:
        st.error(res["error"])
        if res.get("details"):
            with st.expander("Technical details"):
                st.code(res["details"])
        return
    if res["answer"]:
        if res.get("forced_answer"):
            st.info("The agent reached its step limit, so this answer uses only the results it had gathered by then.")
        st.markdown(res["answer"])
    else:
        st.warning("The agent reached its step limit without a final answer.")
    m = res["metrics"]
    tokens = f" · {m['input_tokens'] + m['output_tokens']} tokens" if m.get("input_tokens") is not None else ""
    st.caption(f"Model: {res['model']} · {m['tool_calls']} tool calls · {m['model_calls']} model calls{tokens}")
    with st.expander("How the agent got there (Thought → Action → Observation)"):
        for s in res["steps"]:
            if s["type"] == "model":
                if s["thought"] and s["tool_calls"]:
                    st.markdown(f"**Thought:** {s['thought']}")
                for c in s["tool_calls"]:
                    st.code(f"{c['tool']}({json.dumps(c['args'])})", language="json")
            else:
                st.markdown(f"**Observation** from `{s['tool']}`")
                st.code(s["result"][:700] + (" ..." if len(s["result"]) > 700 else ""), language="json")


# ---------- Step 3: learning plan, built by code from the agent's own tool result (no extra model call) ----------
def find_compare(res):
    """The compare_skills result for the user's target level (the agent may also run extra checks at other levels)."""
    pending, found = [], []
    for s in res.get("steps", []):
        if s["type"] == "model":
            pending += s["tool_calls"]
        else:
            call = pending.pop(0) if pending else {"args": {}}
            if s["tool"] == "compare_skills":
                try:
                    d = json.loads(s["result"])
                except ValueError:
                    continue
                if isinstance(d, dict) and "error" not in d:
                    found.append((call.get("args", {}), d))
    if not found:
        return None
    for args, d in reversed(found):
        if args.get("experience_level") == res.get("target_level"):
            return d
    return found[0][1]


def skills_table(rows, n, with_gloss=True):
    data = [{"Skill": r["skill"],
             "What it is": glossary.GLOSSARY.get(r["skill"], ""),
             "How common": glossary.band(r["pct"]),
             "Share of postings": r["pct"],
             "Postings": f"{r['count']} of {n}"} for r in rows]
    st.dataframe(pd.DataFrame(data), hide_index=True,
                 column_config={"Share of postings": st.column_config.ProgressColumn("Share of postings", min_value=0, max_value=100, format="%.0f%%")})


def example_postings(gaps):
    by_id = core.df.set_index("job_id")
    for g in gaps:
        lines = []
        for j in g.get("example_job_ids", []):
            if j in by_id.index:
                r = by_id.loc[j]
                url = r.get("job_posting_url")
                title = f"{r['title']} · {r['company_name'] if pd.notna(r['company_name']) else 'company not listed'} · {r['location']}"
                lines.append(f"- [{title}]({url})" if isinstance(url, str) and url.startswith("http") else f"- {title} (job ID {j})")
        if lines:
            st.markdown(f"**{g['skill']}**\n" + "\n".join(lines))


def render_plan(result_key):
    res = st.session_state.get(result_key)
    if not res or "error" in res:
        st.caption("Your learning plan appears here after you build a roadmap.")
        return
    d = find_compare(res)
    if d is None:
        st.info("The agent did not produce a skills comparison this time, so there is no learning plan table. Try building the roadmap again.")
        return
    n = d["n_postings"]
    groups = [("Technologies to learn", d["technology"]), ("Concepts to learn", d["concept"])] if "technology" in d else [("Skills to learn", d)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Postings analysed", n)
    c2.metric("Your skills recognised", len(d["user_skills_recognized"]))
    c3.metric("Skills worth adding", sum(len(g["gaps"]) for _, g in groups))
    if n < 50:
        st.info(f"Only {n} postings were analysed. One posting moves a percentage by about {100 / n:.1f} points, so small differences between skills are not reliable.")
    for title, g in groups:
        st.markdown(f"#### {title}")
        if g["gaps"]:
            hint = (" If several are alternatives (for example the cloud platforms AWS, Azure and GCP), learning one first is a common approach."
                    if title.startswith("Technologies") else "")
            st.caption("Sorted by how often postings ask for them." + hint)
            skills_table(g["gaps"], n)
        else:
            st.write("No gaps in the most-requested skills of this kind.")
    st.markdown("#### Skills you already have")
    st.caption("How often postings mention each of your skills. A low share means few postings ask for it; it does not mean the skill is not worth having.")
    skills_table(d["user_skill_shares"], n)
    with st.expander("See example postings for each skill to add"):
        st.caption("Real postings from the snapshot. They are from April 2024, so some links may no longer work.")
        for _, g in groups:
            example_postings(g["gaps"])
    st.caption("Shares and counts come from the postings snapshot. The short descriptions of each skill are general knowledge, not from the postings.")


roadmap_question = demo.roadmap_question


df = core.df
st.title("Job Market Intelligence Agent")
st.caption(f"Data engineer postings · LinkedIn snapshot listed {df.listed_dt.min().date()} to {df.listed_dt.max().date()} · "
           f"{len(df)} postings after de-duplication · not live market data")

with st.sidebar:
    st.header("About")
    st.write("A ReAct-style agent: it decides which tool to call next (search, read, count, compare), reads the result, and repeats until it can answer from the postings.")
    st.write("Open **How the agent got there** under any answer to see its thoughts, actions and observations.")
    st.write("It can only answer from this snapshot. It cannot answer salary questions or questions about other roles, countries or years.")
    with st.expander("How skills are counted"):
        st.write(f"Skills come from a dictionary of {len(core.SKILLS)} keyword patterns (for example, PySpark counts as Spark) matched against each posting's title and description. "
                 "A posting counts once per skill. Skills missing from the dictionary are never counted, and a keyword can match a different meaning (for example, a company name). "
                 "Counts are computed by code, not by the AI model.")
        st.write(f"Postings flagged as duplicate text were removed, leaving {len(core.df)}. Example job IDs refer to this snapshot.")

    with st.expander("Saved results (saves your Groq quota)"):
        offline = st.checkbox("Demo mode: saved results only, never call Groq", value=os.environ.get("JOBAGENT_OFFLINE") == "1", key="offline",
                              help="Safe for a live demo: saved results are replayed, and if there is none the app says so instead of spending quota.")
        st.session_state.setdefault("use_saved", True)
        if offline:
            st.session_state["use_saved"] = True      # shown ticked (and greyed out) while demo mode is on
        use_saved = st.checkbox("Reuse saved results when available", key="use_saved", disabled=offline,
                                help="Identical questions replay from the saved_runs folder instead of calling Groq. Always on in demo mode.") or offline
        saved_now = sorted(store.load().values(), key=lambda r: r["saved_at"])
        st.caption(f"{len(saved_now)} saved run(s) · code version {store.code_version()}")
        for r in saved_now:
            tl = r["result"].get("target_level")
            st.caption("• " + r["saved_at"][5:16].replace("T", " ") + " · " + (f"Roadmap, {tl}" if tl else r["question"][:58]))
        if st.checkbox("I want to delete all saved results", key="confirm_clear"):
            if st.button("Delete saved results"):
                store.clear()
                st.success("Deleted.")
        st.caption("Saved results are only reused when the question, the data and the code are unchanged.")

tab_road, tab_ask = st.tabs(["Skills roadmap", "Ask a question"])

with tab_road:
    left, right = st.columns(2)
    with left:
        st.subheader("1. Your profile")
        up = st.file_uploader("Upload your resume (PDF, DOCX or TXT), optional", type=["pdf", "docx", "txt"])
        detected = []
        if up is not None:
            try:
                detected = core.extract_skills_from_text(resume.read_resume_text(up.getvalue(), up.name))
                st.success(f"Found {len(detected)} known skills in your resume. Review them below.")
            except ValueError as e:
                st.error(str(e))
        st.caption("Your resume is read on this computer. Only the skill names you confirm below are sent to the AI model.")
        skills = st.multiselect("Skills you have (add or remove as needed)", ALL_SKILLS, default=detected,
                                key=f"skills_{up.name}_{up.size}" if up is not None else "skills_manual")
        level = st.selectbox("Target level", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index("Mid-Senior level") if "Mid-Senior level" in LEVEL_OPTIONS else 0)
        thorough = st.checkbox("Check the evidence more thoroughly",
                               help="The agent also reads an example posting and checks small samples at other levels. More steps use more of your free Groq quota, so it may pause for up to a few minutes to stay under the per-minute token limit.")
        go = st.button("Build my roadmap", type="primary", disabled=not skills)
    with right:
        st.subheader("2. Your roadmap in brief")
        if go:
            run_question(roadmap_question(skills, level, thorough), "res_road",
                         extra={"target_level": None if level == "Any level" else level})
        render("res_road")
    st.divider()
    st.subheader("3. Your learning plan")
    render_plan("res_road")

with tab_ask:
    st.subheader("Ask about the data engineer job market")
    st.write("Try an example:")
    for i, ex in enumerate(EXAMPLES):
        st.button(ex, key=f"ex{i}", on_click=lambda e=ex: st.session_state.update(q=e))
    question = st.text_area("Your question", key="q", height=90)
    if st.button("Ask the agent", type="primary", disabled=not question.strip()):
        run_question(question.strip(), "res_ask")
    render("res_ask")
