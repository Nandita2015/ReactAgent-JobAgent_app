"""Data layer and tools for the Job Market Intelligence Agent.

Loads the prepared LinkedIn data-engineer postings, detects skills with a dictionary, and defines the tools
(search_postings, read_posting, aggregate_skills, compare_skills, skill_coverage). No LLM is used here.
"""
import os
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

DATA_PATH = os.environ.get("JOBAGENT_DATA", str(Path(__file__).resolve().parent.parent / "data" / "data_engineer_prepared.csv"))

# ---- 1. Load and prepare the data (keep postings not flagged as duplicate text, then drop exact duplicate descriptions)
raw = pd.read_csv(DATA_PATH)
df = raw.copy()
df["listed_dt"] = pd.to_datetime(df["listed_time"], unit="ms")
df["experience_level"] = df["formatted_experience_level"].fillna("Not listed")
df["text"] = df["title"].fillna("") + ". " + df["description"].fillna("") + " " + df["skills_desc"].fillna("")

n_raw = len(df)
df = df[~df["duplicate_text_flag"]]
n_after_flag = len(df)
df = df.drop_duplicates("description").reset_index(drop=True)

LEVELS = sorted(df["experience_level"].unique())
WORK_TYPES = sorted(df["formatted_work_type"].unique())

# ---- 2. Skill dictionary
SKILLS = {
 "Python": r"\bpython\b", "SQL": r"\bsql\b", "Spark": r"\b(?:py)?spark\b", "Scala": r"\bscala\b", "Java": r"\bjava\b",
 "AWS": r"\b(?:aws|amazon web services)\b", "Azure": r"\bazure\b", "GCP": r"\b(?:gcp|google cloud)\b",
 "Snowflake": r"\bsnowflake\b", "Databricks": r"\bdatabricks\b", "Airflow": r"\bairflow\b", "Kafka": r"\bkafka\b",
 "dbt": r"\bdbt\b", "ETL/ELT": r"\b(?:etl|elt)\b", "Data modeling": r"\bdata[\s-]+model(?:l)?ing\b",
 "Data warehousing": r"\bdata[\s-]*warehous\w*", "Data lake": r"\bdata[\s-]*lake\w*", "Data pipelines": r"\bdata[\s-]+pipelines?\b",
 "Redshift": r"\bredshift\b", "BigQuery": r"\bbig\s?query\b", "Hadoop": r"\bhadoop\b", "Hive": r"\bhive\b",
 "NoSQL": r"\bno-?sql\b", "MongoDB": r"\bmongo\s?db\b", "PostgreSQL": r"\bpostgres(?:ql)?\b", "MySQL": r"\bmysql\b",
 "Oracle": r"\boracle\b", "Docker": r"\bdocker\b", "Kubernetes": r"\b(?:kubernetes|k8s)\b", "Terraform": r"\bterraform\b",
 "CI/CD": r"\bci\s?/\s?cd\b", "Git": r"\bgit(?:hub|lab)?\b", "Jenkins": r"\bjenkins\b", "Tableau": r"\btableau\b",
 "Power BI": r"\bpower\s?bi\b", "Looker": r"\blooker\b", "Azure Data Factory": r"\b(?:azure data factory|adf)\b",
 "Synapse": r"\bsynapse\b", "AWS Glue": r"\baws glue\b", "S3": r"\bs3\b", "Machine learning": r"\bmachine learning\b",
 "Pandas": r"\bpandas\b", "Linux": r"\blinux\b", "Shell scripting": r"\b(?:bash|shell script\w*)\b",
 "REST APIs": r"\brest(?:ful)?\s+apis?\b", "Flink": r"\bflink\b", "Cassandra": r"\bcassandra\b",
 "Elasticsearch": r"\belastic\s?search\b", "Data governance": r"\bdata governance\b", "Data quality": r"\bdata quality\b",
 "SSIS": r"\bssis\b", "Informatica": r"\binformatica\b", "Talend": r"\btalend\b", "Agile": r"\bagile\b",
}
SKILL_RX = {k: re.compile(v, re.I) for k, v in SKILLS.items()}
# "concept" = practices and ideas; everything else is a concrete "technology" (language, tool, platform)
CONCEPTS = {"ETL/ELT", "Data modeling", "Data warehousing", "Data lake", "Data pipelines", "Machine learning",
            "Data governance", "Data quality", "CI/CD", "Agile"}
SKILL_TYPE = {k: ("concept" if k in CONCEPTS else "technology") for k in SKILLS}
SKILL_TYPES = ["technology", "concept"]
df["skills"] = df["text"].apply(lambda t: sorted(k for k, rx in SKILL_RX.items() if rx.search(t)))

def normalize_user_skills(items):
    """Map free-text skills (e.g. 'pyspark', 'postgres') to dictionary names. Returns (recognized, unrecognized)."""
    rec, unrec = [], []
    for s in items:
        hits = [(len(m.group()), k) for k, rx in SKILL_RX.items() if (m := rx.search(s))]
        if hits: rec.append(max(hits)[1])
        else: unrec.append(s)
    return sorted(set(rec)), unrec

# ---- 3. Tools
# Searchable text = title + location + company + description. (Skill detection above still uses only title + description.)
df["search_text"] = (df["title"].fillna("") + ". " + df["location"].fillna("") + ". " + df["company_name"].fillna("") + ". "
                     + df["description"].fillna("") + " " + df["skills_desc"].fillna(""))
# min_df=1 keeps words that occur in only one posting (e.g. a country named once); min_df=2 would make them unsearchable
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
X = vec.fit_transform(df["search_text"])

def _subset(experience_level=None, work_type=None, title_contains=None):
    if experience_level and experience_level not in LEVELS:
        return None, {"error": f"Unknown experience_level '{experience_level}'. Valid values: {LEVELS}"}
    if work_type and work_type not in WORK_TYPES:
        return None, {"error": f"Unknown work_type '{work_type}'. Valid values: {WORK_TYPES}"}
    m = pd.Series(True, index=df.index)
    if experience_level: m &= df.experience_level == experience_level
    if work_type: m &= df.formatted_work_type == work_type
    if title_contains: m &= df.title.str.contains(title_contains, case=False, regex=False)
    return m, None

def search_postings(query: str, experience_level: Optional[str] = None, work_type: Optional[str] = None, top_k: int = 5) -> dict:
    """Search data-engineer postings by keywords in title, company, location and description (exact words, no stemming). Optional filters: experience_level, work_type. Returns the top_k best matches (job_id, title, company, location, detected skills). Check each result's location field: a posting can mention a place without being located there."""
    m, err = _subset(experience_level, work_type)
    if err: return err
    sims = linear_kernel(vec.transform([query]), X).ravel()
    sims = np.where(m.values, sims, 0.0)
    order = [i for i in np.argsort(-sims)[:top_k] if sims[i] > 0]
    results = [{"job_id": int(df.job_id[i]), "title": df.title[i], "company": df.company_name[i] if pd.notna(df.company_name[i]) else None,
                "location": df.location[i], "experience_level": df.experience_level[i], "work_type": df.formatted_work_type[i],
                "score": round(float(sims[i]), 3), "skills": df.skills[i][:10]} for i in order]
    note = "" if results else "No relevant postings. Try different keywords or remove filters."
    return {"n_matching": int((sims > 0).sum()), "results": results, "note": note}

def read_posting(job_id: int, max_chars: int = 1500) -> dict:
    """Read one posting by job_id: metadata, detected skills, and the first max_chars characters of the description."""
    hit = df.index[df.job_id == job_id]
    if len(hit) == 0:
        return {"error": f"job_id {job_id} not found. Use a job_id returned by search_postings."}
    r = df.loc[hit[0]]
    text = re.sub(r"\s+", " ", str(r.description)).strip()
    return {"job_id": int(r.job_id), "title": r.title, "company": r.company_name if pd.notna(r.company_name) else None,
            "location": r.location, "experience_level": r.experience_level, "work_type": r.formatted_work_type,
            "skills_detected": r.skills, "description_excerpt": text[:max_chars], "truncated": len(text) > max_chars, "total_chars": len(text)}

def aggregate_skills(experience_level: Optional[str] = None, work_type: Optional[str] = None, title_contains: Optional[str] = None, skill_type: Optional[str] = None, top_n: int = 10) -> dict:
    """Count how many postings mention each skill (computed with pandas, not estimated). Optional filters: experience_level, work_type, title_contains, skill_type ('technology' = languages, tools, platforms; 'concept' = practices such as ETL/ELT, data modeling, Agile; omit for both)."""
    m, err = _subset(experience_level, work_type, title_contains)
    if err: return err
    if skill_type and skill_type not in SKILL_TYPES:
        return {"error": f"Unknown skill_type '{skill_type}'. Valid values: {SKILL_TYPES}"}
    n = int(m.sum())
    if n == 0:
        return {"n_postings": 0, "top_skills": [], "note": "No postings match these filters."}
    counts = df.loc[m, "skills"].explode().dropna().value_counts()
    if skill_type: counts = counts[[SKILL_TYPE[k] == skill_type for k in counts.index]]
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")   # ties broken alphabetically (reproducible)
    below = counts.iloc[top_n: top_n + 5]
    counts = counts.head(top_n)
    out = {"n_postings": n, "top_skills": [{"skill": k, "count": int(v), "pct": round(100 * v / n, 1)} for k, v in counts.items()]}
    if len(below):
        out["next_skills"] = [{"skill": k, "count": int(v), "pct": round(100 * int(v) / n, 1)} for k, v in below.items()]
        out["note"] = "next_skills are the skills ranked just below top_skills. A skill missing from both lists has a lower share than the last one shown, not zero."
    if n < 50: out["warning"] = f"Small sample (n={n}): one posting moves a percentage by about {100/n:.1f} points, so small differences are unreliable."
    return out

COMPARE_SPLITS_BY_TYPE = True      # True: compare_skills without skill_type returns technologies and concepts as two separate lists

def compare_skills(user_skills: List[str], experience_level: Optional[str] = None, work_type: Optional[str] = None, skill_type: Optional[str] = None, top_n: int = 10) -> dict:
    """Compare the user's skills with the top_n most requested skills in the (optionally filtered) postings. skill_type: 'technology' or 'concept'. If skill_type is omitted, technologies and concepts are returned as two separate lists (top_n each). Returns user_skill_shares (the share of postings that mention EACH of the user's skills), plus covered skills and gaps with counts and example job_ids as evidence."""
    if skill_type is None and COMPARE_SPLITS_BY_TYPE:
        parts = {t: compare_skills(user_skills, experience_level, work_type, t, top_n) for t in SKILL_TYPES}
        if any("error" in p for p in parts.values()):
            return next(p for p in parts.values() if "error" in p)
        first = parts[SKILL_TYPES[0]]
        return {"n_postings": first["n_postings"], "user_skills_recognized": first["user_skills_recognized"], "unrecognized": first["unrecognized"],
                "user_skill_shares": first["user_skill_shares"],
                **{t: {"covered": p["covered"], "gaps": p["gaps"]} for t, p in parts.items()}}
    rec, unrec = normalize_user_skills(user_skills)
    agg = aggregate_skills(experience_level, work_type, None, skill_type, top_n)
    if "error" in agg: return agg
    m, _ = _subset(experience_level, work_type)
    names = [r["skill"] for r in agg["top_skills"]]
    sub = df[m].copy()                                   # evidence: postings that mention the most top skills, spread across gaps
    sub["_score"] = sub["skills"].apply(lambda l: sum(k in l for k in names))
    sub = sub.sort_values(["_score", "job_id"], ascending=[False, True])
    comp = df.set_index("job_id")["company_name"].fillna("?").to_dict()
    used, used_comp, covered, gaps = set(), set(), [], []
    for row in agg["top_skills"]:
        if row["skill"] in rec:
            covered.append(row); continue
        cand = sub.loc[sub.skills.apply(lambda l: row["skill"] in l), "job_id"].astype(int).tolist()
        pick = []
        for j in cand:                                   # first choice: unused posting from an unused company
            if len(pick) == 3: break
            if j not in used and (comp[j] == "?" or comp[j] not in used_comp):
                pick.append(j); used_comp.add(comp[j])
        for j in cand:                                   # fallback: any unused posting, then any posting
            if len(pick) == 3: break
            if j not in used and j not in pick: pick.append(j)
        for j in cand:
            if len(pick) == 3: break
            if j not in pick: pick.append(j)
        used.update(pick)
        gaps.append({**row, "example_job_ids": pick})
    n_sub = int(m.sum())
    shares = sorted(({"skill": k, "count": int(cnt), "pct": round(100 * int(cnt) / n_sub, 1)}
                     for k in rec for cnt in [df.loc[m, "skills"].apply(lambda l: k in l).sum()]), key=lambda r: (-r["count"], r["skill"]))
    return {"n_postings": agg["n_postings"], "user_skills_recognized": rec, "unrecognized": unrec,
            "user_skill_shares": shares, "covered": covered, "gaps": gaps}

def skill_coverage(skills: List[str], match: str = "all", experience_level: Optional[str] = None, work_type: Optional[str] = None) -> dict:
    """Share of postings that mention ALL (match='all') or ANY (match='any') of the given skills as one combined number, with example job_ids; match='each' returns each skill's own share in one call. Use it to check claims such as 'learning X and Y would match N% of postings'."""
    if match not in ("all", "any", "each"):
        return {"error": "match must be 'all', 'any' or 'each'."}
    rec, unrec = normalize_user_skills(skills)
    if not rec:
        return {"error": "None of these skills are in the skill dictionary.", "unrecognized": unrec}
    m, err = _subset(experience_level, work_type)
    if err: return err
    n = int(m.sum())
    if n == 0: return {"n_postings": 0, "note": "No postings match these filters."}
    if match == "each":
        rows = sorted(({"skill": k, "count": int(cnt), "pct": round(100 * int(cnt) / n, 1)}
                       for k in rec for cnt in [df.loc[m, "skills"].apply(lambda l: k in l).sum()]), key=lambda r: (-r["count"], r["skill"]))
        return {"n_postings": n, "match": "each", "skills": rows, "unrecognized": unrec}
    hit = df.loc[m, "skills"].apply(lambda l: all(k in l for k in rec) if match == "all" else any(k in l for k in rec))
    ids = df.loc[m, "job_id"][hit].astype(int).sort_values().head(3).tolist()
    return {"n_postings": n, "skills": rec, "unrecognized": unrec, "match": match,
            "n_matching": int(hit.sum()), "pct": round(100 * hit.sum() / n, 1), "example_job_ids": ids}

def extract_skills_from_text(text: str) -> List[str]:
    """Dictionary skills mentioned in free text (e.g. a resume). Runs locally; nothing is sent anywhere."""
    return sorted(k for k, rx in SKILL_RX.items() if rx.search(text or ""))
