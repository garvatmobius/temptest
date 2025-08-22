from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import random
import numpy as np

from pgmpy.models.DiscreteBayesianNetwork import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD


# -------------------------------------------------------------------------------------------------
# Single FUNCTION (no classes): create_dbn()
# Uses **pgmpy** only and focuses on three workflows:
#   1) generate_random_dbn  -> action="random" (uses pgmpy.get_random)
#   2) load_dbn_model       -> action="load"   (uses pgmpy.load)
#   3) manual construction  -> action="manual" (nodes+edges [+ CPDs])
# No org wrappers.
# -------------------------------------------------------------------------------------------------

def create_dbn(
    action: Optional[str] = None,
    *,
    # ---- Random ----
    n_nodes: Optional[int] = None,
    edge_prob: Optional[float] = None,
    node_names: Optional[Sequence[str]] = None,
    latents: bool = False,
    seed: Optional[int] = None,

    # ---- Load ----
    filename: Optional[str] = None,
    filetype: str = "bif",  # one of {bif, uai, xmlbif, xdsl} per pgmpy

    # ---- Manual ----
    nodes: Optional[Iterable[str]] = None,
    edges: Optional[Iterable[Tuple[str, str]]] = None,
    cpds: Optional[Sequence[TabularCPD]] = None,

    # ---- CPD handling ----
    generate_cpds: bool = False,
    random_cpds: bool = False,   # if True and generate_cpds=True -> use model.get_random_cpds
    n_states: Union[int, Mapping[str, int], None] = None,

    # ---- Common ----
    validate: bool = True,
    **reader_kwargs: Any,  # forwarded to pgmpy.load
) -> DiscreteBayesianNetwork:
    """
    One-stop builder/loader for a *Discrete Bayesian Network* using **pgmpy** only.

    If `action` is omitted, it's inferred:
      - filename                -> "load"
      - n_nodes & edge_prob     -> "random"
      - nodes or edges          -> "manual"

    RANDOM (generate_random_dbn)
    ---------------------------------
    Parameters: n_nodes, edge_prob, node_names (opt), latents (opt), seed (opt)
    Behavior: Uses pgmpy.models.DiscreteBayesianNetwork.get_random.

    LOAD (load_dbn_model)
    ---------------------------------
    Parameters: filename, filetype in {bif, uai, xmlbif, xdsl}, **reader_kwargs
    Behavior: Uses pgmpy.models.DiscreteBayesianNetwork.load. If `generate_cpds=True` and the
              loaded model has no CPDs, CPDs are attached (uniform by default, or random if
              `random_cpds=True`).

    MANUAL (nodes & edges & CPDs)
    ---------------------------------
    Parameters: nodes, edges, cpds OR generate_cpds(+n_states)
    Behavior: Builds a DBN from nodes/edges and attaches CPDs. `n_states` can be an int
              (same for all variables) or a dict(var->card). Auto-CPDs are uniform by default
              or random via pgmpy `get_random_cpds` if `random_cpds=True`.
    """

    def _infer_action() -> str:
        if action:
            return str(action).lower().strip()
        if filename:
            return "load"
        if n_nodes is not None and edge_prob is not None:
            return "random"
        if nodes is not None or edges is not None:
            return "manual"
        raise ValueError("Couldn't infer action. Provide filename (load), n_nodes+edge_prob (random), or nodes/edges (manual).")

    def _set_seed(s: Optional[int]) -> None:
        if s is not None:
            random.seed(s)
            np.random.seed(s)

    def _uniform_cpds(model: DiscreteBayesianNetwork,
                      n_states_: Union[int, Mapping[str, int], None]) -> List[TabularCPD]:
        if n_states_ is None:
            n_states_ = 2
        if isinstance(n_states_, int):
            card = {v: int(n_states_) for v in model.nodes()}
        else:
            card = {v: int(n_states_.get(v, 2)) for v in model.nodes()}

        out: List[TabularCPD] = []
        for v in model.nodes():
            parents = list(model.get_parents(v)) if hasattr(model, "get_parents") else []
            v_card = card[v]
            if parents:
                p_cards = [card[p] for p in parents]
                cols = int(np.prod(p_cards))
                vals = np.full((v_card, cols), 1.0 / v_card, dtype=float)
                out.append(TabularCPD(variable=v, variable_card=v_card, values=vals,
                                      evidence=parents, evidence_card=p_cards))
            else:
                vals = np.full((v_card, 1), 1.0 / v_card, dtype=float)
                out.append(TabularCPD(variable=v, variable_card=v_card, values=vals))
        return out

    def _add_cpds_safe(model: DiscreteBayesianNetwork, cpds_: Sequence[TabularCPD]) -> None:
        # Remove any existing CPD for the same variable to avoid duplicates
        existing = {getattr(c, "variable", None) for c in getattr(model, "cpds", [])}
        for cpd in cpds_:
            if cpd.variable in existing and hasattr(model, "remove_cpds"):
                try:
                    model.remove_cpds(cpd.variable)
                except Exception:
                    pass
        model.add_cpds(*cpds_)

    def _attach_cpds(model: DiscreteBayesianNetwork) -> None:
        """Attach CPDs according to flags: random via pgmpy.get_random_cpds, else uniform."""
        if random_cpds and hasattr(model, "get_random_cpds"):
            model.get_random_cpds(n_states=n_states, inplace=True, seed=seed)
        else:
            _add_cpds_safe(model, _uniform_cpds(model, n_states))

    # ------------------ dispatch ----------------------------
    _set_seed(seed)
    mode = _infer_action()

    if mode == "random":
        if n_nodes is None or edge_prob is None:
            raise ValueError("action='random' requires n_nodes and edge_prob")
        model = DiscreteBayesianNetwork.get_random(
            n_nodes=n_nodes,
            edge_prob=edge_prob,
            node_names=list(node_names) if node_names is not None else None,
            latents=latents,
            seed=seed,
        )
        if generate_cpds:
            _attach_cpds(model)

    elif mode == "load":
        if not filename:
            raise ValueError("action='load' requires filename")
        model = DiscreteBayesianNetwork.load(filename=filename, filetype=filetype, **reader_kwargs)
        # If asked, only add CPDs if none were loaded.
        if generate_cpds and not getattr(model, "cpds", []):
            _attach_cpds(model)

    elif mode == "manual":
        model = DiscreteBayesianNetwork()
        if nodes is not None:
            model.add_nodes_from(list(nodes))
        if edges is not None:
            model.add_edges_from(list(edges))
        if cpds:
            _add_cpds_safe(model, list(cpds))
        elif generate_cpds:
            _attach_cpds(model)

    else:
        raise ValueError(f"Unknown action '{mode}'. Expected 'random', 'load', or 'manual'.")

    if validate and hasattr(model, "check_model"):
        model.check_model()
    return model


# -----------------------------
# Example calls (commented out)
# -----------------------------
#m1 = create_dbn("random", n_nodes=6, edge_prob=0.3, seed=7, generate_cpds=True, n_states=2)
#m2 = create_dbn("load", filename="asia.bif", filetype="bif")
#m3 = create_dbn("manual", nodes=["A","B","C"], edges=[("A","C"),("B","C")],
#                generate_cpds=True, n_states={"A":2,"B":3,"C":2})
