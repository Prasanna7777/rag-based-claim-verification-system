import os
import sys

HERE = os.path.dirname(__file__)
sys.path.append(os.path.join(HERE, "..", "src"))
sys.path.append(HERE)

import wikipediaapi
import retrieval
import chunk_variants
import retrieval_eval as rev

PAGES = {}


def get_page(wiki, title):
    if title not in PAGES:
        PAGES[title] = wiki.page(title)
    return PAGES[title]


def run_size(name, wiki, model):
    chunk_variants.use_variant(name)
    results, ranks, sizes = [], {}, []
    for claim, (title, golds) in rev.GOLD.items():
        page = get_page(wiki, title)
        if not page.exists():
            continue
        groups, _ = rev.keep_found(rev.as_groups(golds), rev.norm(page.text))
        if not all(groups):
            continue
        sizes.extend(len(c) for c in retrieval.chunk_text(page.text))
        rel, cov = rev.judge(rev.section_aware(model, page, claim), groups)
        results.append((rel, cov))
        ranks[claim] = str(rev.first_rank(cov) or "-")
    return results, ranks, sizes


if __name__ == "__main__":
    wiki = wikipediaapi.Wikipedia(user_agent="chunk-sweep", language="en")
    model = retrieval.get_embedding_model()

    all_ranks, summary = {}, []
    for name in chunk_variants.VARIANTS:
        print(f"running size {name} ...")
        results, ranks, sizes = run_size(name, wiki, model)
        all_ranks[name] = ranks
        summary.append((name, len(results), sum(sizes) / max(len(sizes), 1), rev.score(results)))

    print("\nsection-aware retrieval, by max chunk size")
    print("=" * 66)
    print(f"{'size':<7}{'claims':>7}{'avg chunk':>11}"
          f"{'R@1':>7}{'R@3':>7}{'R@5':>7}{'P@3':>7}{'MRR':>7}")
    print("-" * 66)
    for name, n, avg, s in summary:
        print(f"{name:<7}{n:>7}{avg:>11.0f}"
              f"{s['recall@1']:>7.2f}{s['recall@3']:>7.2f}{s['recall@5']:>7.2f}"
              f"{s['precision@3']:>7.2f}{s['MRR']:>7.2f}")

    print("\nrank by which all required evidence is in, per claim")
    names = list(chunk_variants.VARIANTS)
    print(f"{'claim':<52}" + "".join(f"{n:>8}" for n in names))
    for claim in rev.GOLD:
        row = [all_ranks[n].get(claim, "skip") for n in names]
        print(f"{claim[:50]:<52}" + "".join(f"{r:>8}" for r in row))