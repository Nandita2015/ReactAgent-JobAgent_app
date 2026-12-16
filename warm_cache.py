"""Run the demo scenarios once, live, and save them so the app can replay them later without calling Groq.

    python warm_cache.py             run and save the scenarios that are not saved yet
    python warm_cache.py --thorough  also the thorough-evidence roadmaps (much more quota)
    python warm_cache.py --list      show what is saved (no API calls)

Run it only after the code is final: editing core.py or agent.py later gives saved results a new version and they stop replaying.
"""
import sys

from jobagent import agent, demo, store


def main():
    saved = store.load()
    if "--list" in sys.argv:
        print(f"Code version {store.code_version()} · data {store.data_fingerprint()} · {store.file()}")
        for sc in demo.scenarios(thorough=True):
            rec = saved.get(store.make_key(sc["question"], sc["extra"]))
            print(("  saved  " + rec["saved_at"].replace("T", " ") if rec else "  missing"), "|", sc["label"])
        print(f"{len(saved)} saved run(s) in the file in total (older versions included).")
        return
    todo = [sc for sc in demo.scenarios(thorough="--thorough" in sys.argv) if store.make_key(sc["question"], sc["extra"]) not in saved]
    if not todo:
        print("Everything is already saved. Nothing to run.")
        return
    print(f"{len(todo)} scenario(s) to run, roughly {sum(sc['tokens'] for sc in todo):,} tokens in total (a rough estimate).")
    llm, model = agent.get_llm()
    ag = agent.build_agent(llm)
    for i, sc in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {sc['label']} ...", flush=True)
        try:
            res = agent.run_agent(sc["question"], ag, model, llm=llm, on_wait=lambda s: print(f"    pausing {int(s) + 1}s for the per-minute limit", flush=True))
        except Exception as e:
            print("    FAILED:", agent.explain_error(e))
            print("    Stopping here. Run the same command later; finished runs are already saved.")
            return
        if sc["extra"]:
            res.update(sc["extra"])
        if res["answer"] and not res["hit_step_limit"]:
            store.save(store.make_key(sc["question"], sc["extra"]), sc["question"], res)
            m = res["metrics"]
            print(f"    saved: {m['tool_calls']} tool calls, {m['model_calls']} model calls, tokens {m.get('input_tokens')}+{m.get('output_tokens')}")
        else:
            print("    not saved (it hit the step limit or gave no answer); run again later.")


if __name__ == "__main__":
    main()
