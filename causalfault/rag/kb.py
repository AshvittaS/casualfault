"""Deterministic fictional knowledge base + QA set.

Entities are invented so the LLM cannot answer from parametric memory: the
answer must come from retrieved context. Each entity has a *sibling* with a
confusable name and different facts, which is what makes retrieval faults bite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_SYL = ["vel", "tra", "no", "bra", "sk", "mor", "dan", "ke", "lis", "tor", "quen", "ra",
        "zal", "fen", "dro", "ka", "ly", "son", "mir", "ost", "val", "ne", "rik", "ul"]
_SUFFIX_PAIRS = [("Industries", "Holdings"), ("Systems", "Labs"), ("Works", "Group"),
                 ("Dynamics", "Partners"), ("Foundry", "Collective")]
_FIRST = ["Orla", "Taven", "Mirel", "Joss", "Elka", "Brannoc", "Sefi", "Ulric", "Navi", "Corwen",
          "Ilsa", "Dagny", "Fenn", "Rhosyn", "Kael", "Ysolde"]
_LAST = ["Menhir", "Calloway", "Draskov", "Pellin", "Varga", "Ostrem", "Quill", "Harrow",
         "Linde", "Mobray", "Sarkis", "Teague"]
_PRODUCTS = ["copper valves", "glass lenses", "wind turbines", "ceramic tiles", "river barges",
             "clockwork toys", "salt crackers", "wool blankets", "brass bells", "paper lanterns",
             "solar kettles", "rope bridges", "ink pens", "tin whistles", "oak barrels"]

ATTRIBUTES = ["founded_year", "founder", "hq_city", "employees", "product", "ceo"]
QUESTION_TEMPLATES = {
    "founded_year": "In what year was {name} founded?",
    "founder": "Who founded {name}?",
    "hq_city": "In which city is {name} headquartered?",
    "employees": "How many people does {name} employ?",
    "product": "What is {name} best known for making?",
    "ceo": "Who is the current chief executive of {name}?",
}
_SENTENCES = {
    "founded_year": "{name} was established in the year {v}.",
    "founder": "The company was started by {v}.",
    "hq_city": "Its headquarters are located in the city of {v}.",
    "employees": "{name} employs {v} people across its offices.",
    "product": "The firm is best known for making {v}.",
    "ceo": "The current chief executive is {v}.",
}
_FILLER = [
    "Annual reports are filed each spring with the regional registry.",
    "Several trade journals have profiled the organisation over the years.",
    "The board meets quarterly to review strategy and budgets.",
    "Staff receive training through an internal apprenticeship programme.",
]


@dataclass(frozen=True)
class Document:
    doc_id: str
    entity: str
    text: str


@dataclass(frozen=True)
class QAItem:
    qid: str
    question: str
    answer: str
    entity: str
    attribute: str
    gold_doc: str
    sibling_doc: str
    wrong_answer: str  # sibling's value for the same attribute (used by memory contamination)


@dataclass
class KnowledgeBase:
    docs: list[Document]
    qa: list[QAItem]
    facts: dict[str, dict[str, str]]

    def doc(self, doc_id: str) -> Document:
        return self._index[doc_id]

    def __post_init__(self) -> None:
        self._index = {d.doc_id: d for d in self.docs}


def _name(rng: np.random.Generator) -> str:
    n = rng.integers(2, 4)
    s = "".join(rng.choice(_SYL, n))
    return s.capitalize()


def _person(rng: np.random.Generator) -> str:
    return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"


def build_kb(n_families: int = 70, n_questions: int = 240, seed: int = 7,
             dataset_version: str = "v1") -> KnowledgeBase:
    rng = np.random.default_rng(seed)
    cities = sorted({_name(rng) + rng.choice(["vik", "holm", "port", "ford", "ton"])
                     for _ in range(80)})
    stems: set[str] = set()
    docs: list[Document] = []
    facts: dict[str, dict[str, str]] = {}
    families: list[tuple[str, str]] = []
    while len(families) < n_families:
        stem = _name(rng)
        if stem in stems:
            continue
        stems.add(stem)
        s1, s2 = _SUFFIX_PAIRS[rng.integers(len(_SUFFIX_PAIRS))]
        pair = []
        for suf in (s1, s2):
            name = f"{stem} {suf}"
            f = {
                "founded_year": str(int(rng.integers(1820, 2015))),
                "founder": _person(rng),
                "hq_city": str(rng.choice(cities)),
                "employees": f"{int(rng.integers(40, 9000)):,}",
                "product": str(rng.choice(_PRODUCTS)),
                "ceo": _person(rng),
            }
            facts[name] = f
            order = list(rng.permutation(ATTRIBUTES))
            sents = [f"{name} is a company in the {stem} family of firms."]
            for a in order:
                sents.append(_SENTENCES[a].format(name=name, v=f[a]))
                if rng.random() < 0.4:
                    sents.append(str(rng.choice(_FILLER)))
            if dataset_version == "v2":  # v2: longer documents (more filler up front)
                sents.insert(1, " ".join(rng.choice(_FILLER, 2)))
            did = f"doc_{len(docs):04d}"
            docs.append(Document(did, name, " ".join(sents)))
            pair.append((name, did))
        families.append(tuple(pair))  # type: ignore[arg-type]

    # siblings must differ on each attribute so contamination is detectable
    qa: list[QAItem] = []
    seen = set()
    while len(qa) < n_questions:
        fam = families[rng.integers(len(families))]
        which = int(rng.integers(2))
        (name, did), (sname, sdid) = fam[which], fam[1 - which]
        attr = str(rng.choice(ATTRIBUTES))
        if (name, attr) in seen or facts[name][attr] == facts[sname][attr]:
            continue
        seen.add((name, attr))
        qa.append(QAItem(
            qid=f"q{len(qa):04d}", question=QUESTION_TEMPLATES[attr].format(name=name),
            answer=facts[name][attr], entity=name, attribute=attr, gold_doc=did,
            sibling_doc=sdid, wrong_answer=facts[sname][attr],
        ))
    return KnowledgeBase(docs, qa, facts)
