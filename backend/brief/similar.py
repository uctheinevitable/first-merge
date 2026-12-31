"""Rank locally imported issue discussions without changing the code or docs rankings."""

from dataclasses import dataclass

import bm25s

from backend.index.tokenizer import tokenize
from database.queries.history import HistoricalIssue
from database.queries.retrieval import Issue


# Common issue-template words give unrelated reports an easy match, especially
# in small repositories. Keep this filter local to historical issue search.
_GENERIC = frozenset(
    "the and for with from this that when where what how why which are was were will can "
    "not have has had does did should would could using use used into after before "
    "issue bug fix error report feature request expected actual behavior behaviour "
    "steps reproduce example version python https github com".split()
)


@dataclass(frozen=True)
class SimilarIssue:
    """Keep only display fields. A closed discussion need not have a merged fix."""

    number: int
    title: str
    terms: tuple[str, ...]
    pulls: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class SimilarResults:
    """Distinguish an empty cache from a search with no useful overlap."""

    searched: int = 0
    matches: tuple[SimilarIssue, ...] = ()


def _terms(text: str, ignored: frozenset[str]) -> list[str]:
    return [word for word in tokenize(text)
            if len(word) >= 3 and not word.isdecimal() and word not in ignored]


def related(issue: Issue, history: list[HistoricalIssue]) -> SimilarResults:
    """Return up to three BM25 matches with visible shared terms, breaking ties by number.

    A title-to-title match can stand alone. Otherwise require two shared clues
    with at least one in a title, so boilerplate in both bodies is insufficient.
    """
    ignored = _GENERIC.union(tokenize(issue.repository.split("/")[-1]))
    title = set(_terms(issue.title, ignored))
    query = title.union(_terms(issue.body, ignored))
    if not query or not history:
        return SimilarResults(len(history))

    corpus: list[list[str]] = []
    headings: set[str] = set()
    eligible: dict[int, tuple[str, ...]] = {}
    for index, item in enumerate(history):
        heading = _terms(item.title, ignored)
        headings.update(heading)
        tokens = heading + _terms(item.body, ignored)
        corpus.append(tokens)
        shared = query.intersection(tokens)
        both = title.intersection(heading)
        prominent = shared.intersection(title.union(heading))
        if both or (len(shared) >= 2 and prominent):
            terms = sorted(prominent, key=lambda word: (word not in both, word))
            eligible[index] = tuple(terms[:5])
    if not eligible:
        return SimilarResults(len(history))

    # The history batch is small and changes independently of the snapshot.
    # Body-only overlap often comes from shared templates. Score a query body
    # term only if it appears in a historical title. Weight title words twice.
    model = bm25s.BM25()
    model.index(corpus, show_progress=False)
    scores = model.get_scores(sorted(title | (query & headings)))
    if title:
        scores = scores + model.get_scores(sorted(title))
    order = sorted(eligible, key=lambda i: (-float(scores[i]), history[i].number))
    matches = tuple(SimilarIssue(history[i].number, history[i].title, eligible[i], history[i].pulls)
                    for i in order[:3])
    return SimilarResults(len(history), matches)
