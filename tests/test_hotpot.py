import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from causalfault.capture.event_store import EventStore
from causalfault.graph.dependency_graph import build_graph, validate
from causalfault.interventions.fault_injector import FaultInjector
from causalfault.rag.hotpot import (
    HOTPOT_FAULTS,
    HotpotRAGApp,
    chunk,
    hotpot_em,
    hotpot_f1,
    load_hotpot,
    parse_lenient,
    parse_strict,
)
from causalfault.rag.llm import LLMBackend
from causalfault.rag.pipeline import AppConfig


def test_official_metric_semantics():
    assert hotpot_f1("The Beatles", "the beatles") == 1.0
    assert hotpot_f1("yes", "no") == 0.0 and hotpot_f1("Yes.", "yes") == 1.0
    assert hotpot_f1("John Lennon and Paul", "John Lennon") == pytest.approx(2 / 3)
    assert hotpot_em("an apple", "Apple") == 1.0


def test_chunker_respects_size_and_overlap():
    paras = [("T", " ".join(f"w{i:03d}" for i in range(200)))]
    big = chunk(paras, 600, 100)
    small = chunk(paras, 120, 0)
    assert all(len(c) <= 600 for _, c in big) and all(len(c) <= 120 for _, c in small)
    assert len(small) > len(big)
    words_small = sum(len(c.split()) for _, c in small)
    assert words_small == 200                      # no overlap -> every word exactly once
    assert sum(len(c.split()) for _, c in big) > 200  # overlap duplicates some words


def test_parsers():
    assert parse_lenient("Answer: Paris.") == "Paris"
    assert parse_lenient("Paris\nbecause...") == "Paris"
    assert parse_strict("Paris") == ""             # OutputParserException swallowed
    assert parse_strict("answer - Paris") == "Paris"


class EchoGold(LLMBackend):
    """Answers with the first sentence-initial capitalised token of passage [1], plus prefix
    only when the prompt asks for the format: exercises template x parser contract."""
    model_id = "echo"

    def _generate(self, batch, params):
        out = []
        for m in batch:
            first = m[1]["content"].split("[1] ", 1)[-1].split(":", 1)[0]
            out.append(("Answer: " if "Answer:" in m[0]["content"] else "") + first)
        return out


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    d = tmp_path_factory.mktemp("hp")
    rows = []
    for k in range(6):
        titles = [f"Gold{k}", f"Other{k}a", f"Other{k}b"]
        rows.append({"id": f"id{k}", "question": f"Which Gold{k} thing?", "answer": f"Gold{k}",
                     "type": "bridge", "level": "easy",
                     "supporting_facts": {"title": [f"Gold{k}"], "sent_id": [0]},
                     "context": {"title": titles,
                                 "sentences": [[f"Gold{k} thing is here."], ["Unrelated text."],
                                               ["More filler."]]}})
    p = d / "h.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return load_hotpot(6, path=p)


def test_template_parser_contract(items):
    app = HotpotRAGApp(None, EchoGold(), AppConfig("H", "echo"), EventStore(None))
    y = lambda fs: np.mean([r.y for r in app.run_batch(items, FaultInjector.from_specs(HOTPOT_FAULTS, fs))])  # noqa: E731
    assert y(set()) == 1.0
    assert y({"prompt_template_bug"}) == 1.0              # lenient parser copes
    assert y({"strict_output_parser"}) == 1.0             # format instruction present
    assert y({"prompt_template_bug", "strict_output_parser"}) == 0.0   # contract broken
    recs = app.run_batch(items[:1], FaultInjector.from_specs(HOTPOT_FAULTS))
    assert validate(build_graph(app.store.trace(recs[0].run_id)))["complete"]
