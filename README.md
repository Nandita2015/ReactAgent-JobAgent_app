# Job Market Intelligence Agent (local app)

A ReAct-style agent over a snapshot of LinkedIn data engineer postings, with a Streamlit front end.
The agent decides which tool to call (search, read, count, compare, coverage), reads the result, and repeats until it can answer.

## Run it in VS Code

1. Install **Python 3.12** (3.11 should also work but is untested; **3.10 will not work**) and the VS Code **Python** extension. On Windows, install from python.org and tick "Add Python to PATH".
2. In VS Code: **File > Open Folder** and choose this folder. Open a terminal (**Terminal > New Terminal**).
3. Create and activate a virtual environment:
   - Windows (PowerShell): `py -3.12 -m venv .venv` then `.venv\Scripts\Activate.ps1` (if PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` in Command Prompt)
   - macOS / Linux: `python3.12 -m venv .venv` then `source .venv/bin/activate`
   - Your prompt should now start with `(.venv)`. In VS Code also pick it: **Ctrl+Shift+P > Python: Select Interpreter > .venv**.
4. Install packages: `python -m pip install -r requirements.txt` (check the end of the output says it installed successfully)
5. Add your key: copy `.env.example` to `.env` and put your Groq key after `GROQ_API_KEY=`.
6. Start the app from the terminal: `python -m streamlit run app.py` (it opens http://localhost:8501). Do not use the VS Code Run (play) button on `app.py`: that runs it as a plain script and does not start the web app.

## Using the app

- **Skills roadmap:** upload a resume (PDF, DOCX or TXT; optional), review the detected skills, pick a target level, click *Build my roadmap*. You get **2. a short plain-language summary** from the agent and **3. a learning plan** (tables of skills to add and skills you have, with plain descriptions, how common each is, and example postings). The plan is built by code from the agent's own tool result, so it adds no extra model call.
  The resume is read on your computer; only the skill names you confirm are sent to the model.
- **Ask a question:** type a question or click an example. One example (salary in Germany) shows the agent declining correctly.
- Under every answer, **How the agent got there** shows each Thought, Action and Observation.

## Files

- `app.py` front end
- `jobagent/core.py` data loading, skill dictionary, and the tools (no LLM)
- `jobagent/agent.py` model selection, system prompt, ReAct agent, trace and metrics
- `jobagent/resume.py` local resume reader
- `jobagent/store.py` saved results (replay without calling Groq)
- `jobagent/demo.py` the demo scenarios and question wording shared by the app and `warm_cache.py`
- `warm_cache.py` runs and saves the demo scenarios once
- `check_limits.py` shows your current Groq limits
- `jobagent/glossary.py` plain-language description of each skill (general knowledge written by the team, not from the postings)
- `data/data_engineer_prepared.csv` the prepared postings
- `samples/sample_resume.txt` a fictional resume for demos

## Settings (top of `jobagent/agent.py` and `jobagent/core.py`)

`USE_COVERAGE_TOOL`, `ALLOW_GENERAL_KNOWLEDGE`, `COMPARE_SPLITS_BY_TYPE`. Record their values, the model name and the library versions in your report.

## Demo tips (so your code is not on screen)

- Start the app before the demo and share only the **browser window**, not VS Code. Do not open `.env`.
- Use the fictional sample resume, or your own. Run each demo question once beforehand: free-tier limits and the network can fail live, so keep screenshots or a short recording as a backup.
- Keep **How the agent got there** open to show the ReAct trace.

## Saving results to protect your Groq quota

The app saves every finished live run to `saved_runs/app_runs.jsonl` (one line per run, like the notebook's `eval_runs.jsonl`). An identical question is then answered **from the file, with no Groq call at all** (not even the model-list request), and the page says "Saved result from ...". A saved run is reused only if the question, the data file and the code (`core.py` and `agent.py`) are unchanged; the sidebar shows the current code version.

- **Before the demo:** finish all code edits, then run `python warm_cache.py` once. It runs the sample-resume roadmaps and the four example questions live (paced) and saves them. `python warm_cache.py --list` shows what is saved without calling the API; `--thorough` also saves the thorough roadmaps (much more quota).
- **During the demo:** tick **Demo mode: saved results only** in the sidebar (or set `JOBAGENT_OFFLINE=1` in `.env`). If there is no saved result the app says so and never calls Groq. **Run live instead** re-runs one answer live and replaces the saved one.
- **Back it up:** copy `saved_runs/app_runs.jsonl` somewhere safe (the same idea as saving to Google Drive). Copy it back into `saved_runs/` on another computer to reuse it.
- Failed runs and runs that hit the step limit are not saved. If you edit `core.py` or `agent.py` later, old saved runs stop replaying (by design, so a saved answer always matches the code that made it).
- Say in your demo that these are saved runs of the same agent; the page labels them.

## Free-tier limits

Groq's free plan caps tokens per minute (8,000 for `openai/gpt-oss-120b` when this was written) and per day. The agent counts the tokens each model call uses and **pauses between steps** when the next call could pass the per-minute cap, so multi-step runs can take a few minutes. If a limit is reached, the app names it (for example tokens per day) and shows when Groq says to try again. Set `GROQ_TPM` in `.env` if your limit differs.

## Checking your Groq limits

Run `python check_limits.py` in the project folder (with the venv active). It sends one tiny request (under 100 tokens) and tells you whether you are blocked, which limit it is (per minute or per day), and how long to wait.

## Troubleshooting

- *Model not found / 404*: set `GROQ_MODEL` in `.env` to a model your key can use (the app picks one automatically when it is empty).
- *429 / rate limit*: free tiers have per-minute and per-day limits. Wait and retry, or check your limits in the Groq console.
- *No text found in a PDF*: it may be a scanned image; upload a DOCX or TXT version.
- Skill detection uses a keyword dictionary, so review the detected skills (for example, "Oracle" can match an employer name).
