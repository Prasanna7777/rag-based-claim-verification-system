"""
Retrieval-only evaluation: recall@k, precision@k and MRR for section-aware vs flat retrieval.
Uses a pinned article and gold phrases per claim, so it needs no Groq calls.
Run from the project root:  python evaluation/retrieval_eval.py
"""
import os
import re
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import wikipediaapi
import retrieval

# claim -> (pinned article title, gold evidence).
# Gold evidence is either
#   a list of phrases            -> one piece of evidence; any phrase counts
#   a list of lists of phrases   -> several pieces, ALL needed for the verdict
#                                   (e.g. both sides of a MISLEADING claim)
# A chunk is "relevant" if it contains any gold phrase (used for precision).
# A claim is "found at rank r" only when every required piece appears in the top r
# (used for recall and MRR).
# Phrases copied from en.wikipedia.org on 2026-11-27. If an article is edited later and a
# phrase disappears, the script prints 'skipped (gold phrase not in article)'. Update it then.
GOLD = {
    "The Eiffel Tower is located in Paris": (
        "Eiffel Tower", ["lattice tower on the Champ de Mars in Paris"]),
    "The Eiffel Tower was the tallest structure in the world": (
        "Eiffel Tower", ["tallest structure when completed in 1889"]),
    "The Eiffel Tower is the tallest structure in the world": (
        "Eiffel Tower", ["until 1929 when the Chrysler Building",
                         "until the Chrysler Building in New York City was finished"]),
    "World War II ended in 1945": (
        "World War II", ["signed a surrender document on 2 September 1945",
                         "unconditional surrender on 8 May 1945"]),
    "Elizabeth II is the current Queen of the United Kingdom": (
        "Elizabeth II", ["until her death in 2022",
                         "succeeded by her eldest son, Charles III"]),
    "The Great Wall of China is one continuous wall": (
        "Great Wall of China", ["is a series of fortifications"]),
    "The Great Wall of China can be seen from space": (
        "Great Wall of China", ["Leroy Chiao"]),
    "Albert Einstein developed the theory of relativity": (
        "Albert Einstein", ["best known for developing the theory of relativity"]),
    "Einstein failed math in school": (
        "Albert Einstein", ["excelled at physics and mathematics from an early age",
                            "performed with distinction in physics and mathematics"]),
    "Python is a programming language created by Guido van Rossum": (
        "Python (programming language)", ["Guido van Rossum began working on Python",
                                          "conceived in the late 1980s by Guido van Rossum"]),
    "The currency of Japan is the yen": (
        "Japan", ["Japanese yen is the world's third-largest reserve currency"]),
    "Bats are completely blind": (
        "Bat", ["no species is truly blind", "have good eyesight", "well-developed eyesight"]),
    "Napoleon Bonaparte was extremely short for his era": (
        "Napoleon", [["small and thin"],          # described as small
                     ["below middle size"]]),     # how small: a bit below average, not extreme
    "Mount Everest is the tallest mountain on Earth by elevation": (
        "Mount Everest", ["highest mountain on Earth above sea level"]),
    "The Statue of Liberty is located in Los Angeles": (
        "Statue of Liberty", ["located on Liberty Island", "in New York Harbor"]),
    "BTS has an album named Arirang": (
        "Arirang (album)", ["sixth Korean-language and tenth overall studio album"]),
    "Deadline is an EP released by BTS": (
        "Deadline (EP)", ["extended play (fourth overall) by South Korean girl group Blackpink"]),
    "BTS is currently on the Arirang world tour.": (
        "BTS", [["world tour, with concerts around the globe"],     # 2026-2027 tour announced
                ["kicked off their global tour on April 9"]]),      # tour actually started
}

KS = (1, 3, 5)
MAX_K = max(KS)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def as_groups(golds):
    """A flat list of phrases is one group; a list of lists is several required groups."""
    if golds and all(isinstance(g, (list, tuple)) for g in golds):
        return [list(g) for g in golds]
    return [list(golds)]


def keep_found(groups, article):
    """Drops phrases not present in the article. Returns (groups, missing phrases)."""
    kept, missing = [], []
    for group in groups:
        found = [g for g in group if norm(g) in article]
        missing += [g for g in group if norm(g) not in article]
        kept.append(found)
    return kept, missing


def judge(chunks, groups):
    """Returns (relevant flags per rank, covered flags per rank), both MAX_K long.
    covered[i] is True when every group has a match somewhere in the top i+1 chunks."""
    chunks = list(chunks[:MAX_K])
    relevant, covered, seen = [], [], set()
    for c in chunks:
        nc = norm(c)
        hits = {gi for gi, group in enumerate(groups) if any(norm(p) in nc for p in group)}
        relevant.append(bool(hits))
        seen |= hits
        covered.append(len(seen) == len(groups))
    pad = MAX_K - len(chunks)
    return relevant + [False] * pad, covered + [covered[-1] if covered else False] * pad


def first_rank(covered):
    return next((i + 1 for i, x in enumerate(covered) if x), None)


def dedupe(chunks):
    seen, out = set(), []
    for c in chunks:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def section_aware(model, page, claim):
    results = retrieval.retrieve_for_claim(model, page, claim, top_n_sections=2, top_k_chunks=MAX_K)
    return dedupe([r["text"] for r in results])


def flat(model, page, claim):
    chunks = retrieval.chunk_text(page.text)
    index = retrieval.embed_and_index(model, chunks)
    results = retrieval.retrieve_relevant_chunks(model, index, chunks, claim, top_k=min(MAX_K, len(chunks)))
    return dedupe([r["text"] for r in results])


def score(results):
    """results: list of (relevant flags, covered flags), one per claim."""
    n = len(results)
    out = {}
    for k in KS:
        out[f"recall@{k}"] = sum(cov[k - 1] for _, cov in results) / n
        out[f"precision@{k}"] = sum(sum(rel[:k]) / k for rel, _ in results) / n
    rr = [1 / r if (r := first_rank(cov)) else 0.0 for _, cov in results]
    out["MRR"] = sum(rr) / n
    return out


if __name__ == "__main__":
    wiki = wikipediaapi.Wikipedia(user_agent="retrieval-eval", language="en")
    model = retrieval.get_embedding_model()

    modes = {"section-aware": section_aware, "flat": flat}
    flags = {m: [] for m in modes}
    used = []

    print(f"{'claim':<62}{'section':>9}{'flat':>7}   (rank by which all required evidence is in)")
    print("-" * 90)
    for claim, (title, golds) in GOLD.items():
        if not golds:
            print(f"{claim[:60]:<62} skipped (no gold phrase yet)")
            continue
        page = wiki.page(title)
        if not page.exists():
            print(f"{claim[:60]:<62} skipped (article not found: {title})")
            continue
        article = norm(page.text)
        groups, missing = keep_found(as_groups(golds), article)
        if not all(groups):
            print(f"{claim[:60]:<62} skipped (a required piece has no phrase in the article: {missing})")
            continue
        if missing:
            print(f"  note: phrase not in article, ignored: {missing}")

        ranks = {}
        for name, fn in modes.items():
            rel, cov = judge(fn(model, page, claim), groups)
            flags[name].append((rel, cov))
            ranks[name] = str(first_rank(cov) or "-")
        used.append(claim)
        print(f"{claim[:60]:<62}{ranks['section-aware']:>9}{ranks['flat']:>7}")

    print("-" * 90)
    print(f"claims scored: {len(used)}")
    for name in modes:
        if flags[name]:
            print(f"\n{name}")
            for key, val in score(flags[name]).items():
                print(f"  {key:<14}{val:.2f}")