"""The demo scenarios shared by the app and warm_cache.py (so both build exactly the same questions)."""
from pathlib import Path

from . import core

EXAMPLES = [
    "I know Python and SQL. Which skills should I add to qualify for mid-senior data engineer roles?",
    "How do the top technologies in entry-level data engineer postings differ from mid-senior ones?",
    "What share of mid-senior postings mention both Python and SQL?",
    "What is the average data engineer salary in Germany?",
]


def roadmap_question(skills, level, thorough=False):
    target = f"{level} data engineer roles" if level != "Any level" else "data engineer roles"
    q = (f"I know {', '.join(sorted(skills))}. Which skills should I add to qualify for {target}? "
         "Please write for a beginner in simple words, under 150 words, with no tables and no lists of job IDs (they are shown separately): "
         "one or two sentences on how my skills match what postings ask for, then the three most important things to learn first. "
         "Give each reason using only the numbers, in everyday phrases like 'asked for in about half of postings'. "
         "Do not explain what the skills are or what they do; a glossary is shown separately.")
    if thorough:
        q += (" Before you answer: (1) read one example posting for the most important missing technology and say in one sentence what that posting actually asks for; "
              "(2) if fewer than 50 postings were analysed, also check the same skills across all levels and say in one sentence whether the main gaps are the same.")
    return q


def sample_skills():
    text = (Path(__file__).resolve().parent.parent / "samples" / "sample_resume.txt").read_text(encoding="utf-8")
    return core.extract_skills_from_text(text)


def scenarios(thorough=False):
    """The demo runs worth saving: roadmaps for the sample resume, plus the four example questions."""
    skills, out = sample_skills(), []
    for level in ("Mid-Senior level", "Entry level"):
        out.append({"label": f"Roadmap, sample resume, {level}", "question": roadmap_question(skills, level), "extra": {"target_level": level}, "tokens": 5500})
        if thorough:
            out.append({"label": f"Roadmap (thorough), sample resume, {level}", "question": roadmap_question(skills, level, True),
                        "extra": {"target_level": level}, "tokens": 20000})
    for q in EXAMPLES:
        out.append({"label": "Ask: " + q[:70], "question": q, "extra": None, "tokens": 4500})
    return out
