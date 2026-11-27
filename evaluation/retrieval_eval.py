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

# claim -> (pinned article title, [gold phrases]).
# A retrieved chunk counts as relevant if it contains ANY of the gold phrases.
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
        "Guido van Rossum", ["creator of the Python programming language"]),
    "The currency of Japan is the yen": (
        "Japanese yen", ["is the official currency of Japan"]),
    "Bats are completely blind": (
        "Bat", ["no species is truly blind", "have good eyesight", "well-developed eyesight"]),
    "Napoleon Bonaparte was extremely short for his era": (
        "Napoleon", ["small and thin", "of average height", "below middle size"]),
    "Mount Everest is the tallest mountain on Earth by elevation": (
        "Mount Everest", ["highest mountain on Earth above sea level"]),
    "The Statue of Liberty is located in Los Angeles": (
        "Statue of Liberty", ["located on Liberty Island", "in New York Harbor"]),
    "BTS has an album named Arirang": (
        "Arirang (album)", ["sixth Korean-language and tenth overall studio album"]),
    "Deadline is an EP released by BTS": (
        "Deadline (EP)", ["extended play (fourth overall) by South Korean girl group Blackpink"]),
    "BTS is currently on the Arirang world tour.": (
        "BTS", ["world tour, with concerts around the globe",
                "kicked off their global tour on April 9"]),
}

KS = (1, 3, 5)
MAX_K = max(KS)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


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


def score(flags_per_claim):
    n = len(flags_per_claim)
    out = {}
    for k in KS:
        out[f"recall@{k}"] = sum(any(f[:k]) for f in flags_per_claim) / n
        out[f"precision@{k}"] = sum(sum(f[:k]) / k for f in flags_per_claim) / n
    rr = []
    for f in flags_per_claim:
        rank = next((i + 1 for i, x in enumerate(f) if x), None)
        rr.append(1 / rank if rank else 0.0)
    out["MRR"] = sum(rr) / n
    return out


if __name__ == "__main__":
    wiki = wikipediaapi.Wikipedia(user_agent="retrieval-eval", language="en")
    model = retrieval.get_embedding_model()

    modes = {"section-aware": section_aware, "flat": flat}
    flags = {m: [] for m in modes}
    used = []

    print(f"{'claim':<62}{'section':>9}{'flat':>7}   (rank of first relevant chunk)")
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
        missing = [g for g in golds if norm(g) not in article]
        golds = [g for g in golds if norm(g) in article]
        if not golds:
            print(f"{claim[:60]:<62} skipped (no gold phrase found in article: {missing})")
            continue
        if missing:
            print(f"  note: phrase not in article, ignored: {missing}")

        ranks = {}
        for name, fn in modes.items():
            chunks = fn(model, page, claim)
            f = [any(norm(g) in norm(c) for g in golds) for c in chunks]
            f += [False] * (MAX_K - len(f))
            flags[name].append(f)
            ranks[name] = next((str(i + 1) for i, x in enumerate(f) if x), "-")
        used.append(claim)
        print(f"{claim[:60]:<62}{ranks['section-aware']:>9}{ranks['flat']:>7}")

    print("-" * 90)
    print(f"claims scored: {len(used)}")
    for name in modes:
        if flags[name]:
            print(f"\n{name}")
            for key, val in score(flags[name]).items():
                print(f"  {key:<14}{val:.2f}")