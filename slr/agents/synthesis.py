"""Agent de synthèse : rédige la réponse par RQ, chaque affirmation citée [titre, page N, chunk ID]."""
from __future__ import annotations

from ..index.hybrid_index import HybridIndex
from ..llm import LLMGateway
from ..models import Answer, Evidence, abstain_message
from ..security import SYSTEM_GUARD, wrap_untrusted

LEAD = {"fr": "Éléments trouvés dans le corpus :", "en": "Evidence found in the corpus:"}


def cite(index: HybridIndex, ev: Evidence) -> str:
    chunk = index.get_chunk(ev.chunk_id)
    title = (chunk.title if chunk else ev.paper_id).replace("[", "(").replace("]", ")")
    if len(title) > 60:
        title = title[:57].rstrip() + "..."
    return f"[{title}, page {ev.page}, chunk {ev.chunk_id}]"


class SynthesisAgent:
    def __init__(self, index: HybridIndex, llm: LLMGateway):
        self.index, self.llm = index, llm

    def synthesize(self, rq_id: str, question: str, evidence: list[Evidence], language: str, max_items: int = 6) -> Answer:
        if not evidence:
            return Answer(rq_id, abstain_message(language), language, abstained=True)
        ev = evidence[:max_items]

        def fallback() -> str:
            lines = [LEAD.get(language, LEAD["en"])]
            lines += [f"- {e.quote} {cite(self.index, e)}" for e in ev]
            return "\n".join(lines)

        docs = "\n".join(wrap_untrusted(e.chunk_id, e.quote) for e in ev)
        prompt = (f"Question: {question}\n{docs}\nRédige une réponse concise dans la langue de la question "
                  f"({language}), en citant chaque affirmation sous la forme [titre, page N, chunk ID].")
        text = self.llm.ask_text("synthesis", SYSTEM_GUARD, prompt, fallback)
        return Answer(rq_id, text, language)
