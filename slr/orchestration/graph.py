"""Mini-moteur de graphe d'états (noeuds, arêtes, arêtes conditionnelles) + adaptateur LangGraph optionnel."""
from __future__ import annotations

from typing import Any, Callable, Optional

END = "__end__"


class MiniGraph:
    """Équivalent minimal de langgraph.StateGraph : exécution déterministe, sans dépendance."""

    def __init__(self) -> None:
        self.nodes: dict[str, Callable[[Any], Any]] = {}
        self.edges: dict[str, str] = {}
        self.conditional: dict[str, Callable[[Any], str]] = {}
        self.entry: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[Any], Any]) -> None:
        self.nodes[name] = fn

    def set_entry(self, name: str) -> None:
        self.entry = name

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router: Callable[[Any], str]) -> None:
        self.conditional[src] = router

    def next_node(self, current: str, state: Any) -> str:
        if current in self.conditional:
            return self.conditional[current](state)
        return self.edges.get(current, END)

    def run(self, state: Any, max_steps: int = 60) -> Any:
        current = self.entry
        steps = 0
        while current and current != END:
            steps += 1
            if steps > max_steps:                       # garde-fou anti-boucle infinie
                raise RuntimeError("Nombre maximal d'étapes du graphe dépassé")
            state = self.nodes[current](state) or state
            current = self.next_node(current, state)
        return state

    def to_langgraph(self):                              # pragma: no cover (dépendance optionnelle)
        """Construit le même graphe avec LangGraph (pip install langgraph).

        L'état dataclass est transporté dans une clé unique `state` ; les noeuds et routeurs sont
        réutilisés tels quels, ce qui garantit un comportement identique à MiniGraph.
        """
        from typing import TypedDict

        from langgraph.graph import END as LG_END
        from langgraph.graph import StateGraph

        class GState(TypedDict):
            state: Any

        g = StateGraph(GState)
        for name, fn in self.nodes.items():
            g.add_node(name, lambda gs, fn=fn: {"state": fn(gs["state"]) or gs["state"]})
        g.set_entry_point(self.entry)
        for src in self.nodes:
            if src in self.conditional:
                router = self.conditional[src]
                targets = {n: n for n in self.nodes}
                targets[END] = LG_END
                g.add_conditional_edges(src, lambda gs, r=router: r(gs["state"]), targets)
            else:
                g.add_edge(src, LG_END if self.edges.get(src, END) == END else self.edges[src])
        return g.compile()
