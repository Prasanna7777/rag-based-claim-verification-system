import functools

import retrieval

ORIGINAL_CHUNK_TEXT = retrieval.chunk_text

VARIANTS = {
    str(size): functools.partial(ORIGINAL_CHUNK_TEXT, min_chunk_size=100, max_chunk_size=size)
    for size in (1200, 1000, 800, 600, 400)
}


def use_variant(name):
    """Makes every later call to retrieval.chunk_text use the chosen size.
    Call this BEFORE importing pipeline, so pipeline picks up the patched function."""
    fn = VARIANTS[name]
    retrieval.chunk_text = lambda text, *args, **kwargs: fn(text)