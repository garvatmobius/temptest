from pgmpy.models import DiscreteBayesianNetwork as DBN
from pgmpy.factors.discrete import TabularCPD
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, Literal
import numpy as np

# DBN_info_extraction
def do_intervention(dbn: DBN, nodes: list, inplace=False):
    """
    Apply the do-intervention on a DBN.

    Parameters:
    - dbn: DiscreteBayesianNetwork object
    - nodes: List of node names
    - inplace: Modify in place or return a new DBN

    Returns:
    - Modified DBN or None
    """
    return dbn.do(nodes=nodes, inplace=inplace)

def get_dbn_cardinality(dbn: DBN, node=None):
    """
    Get the cardinality of a node or all nodes.

    Parameters:
    - dbn: DiscreteBayesianNetwork object
    - node: Optional node name

    Returns:
    - Cardinality value or dict
    """
    return dbn.get_cardinality(node)

def get_dbn_cpds(dbn: DBN, node=None):
    """
    Get CPD(s) for the given node or all.

    Parameters:
    - dbn: DiscreteBayesianNetwork object
    - node: Optional node name

    Returns:
    - CPD object or list of CPDs
    """
    return dbn.get_cpds(node)

def get_dbn_factorized_product(dbn: DBN):
    """
    Return the factorized product of all CPDs.

    Returns:
    - Factorized product expression
    """
    return dbn.get_factorized_product()

def get_dbn_markov_blanket(dbn: DBN, node: str):
    """
    Get the Markov blanket of a node.

    Parameters:
    - dbn: DiscreteBayesianNetwork object
    - node: Node name

    Returns:
    - List of node names
    """
    return dbn.get_markov_blanket(node)

def get_dbn_state_probability(dbn: DBN, state: dict):
    """
    Get the probability of a particular variable-state assignment.

    Parameters:
    - dbn: DiscreteBayesianNetwork object
    - state: Dictionary like {'A': 0, 'B': 1}

    Returns:
    - Probability float
    """
    return dbn.get_state_probability(state)

def get_dbn_states(dbn: DBN):
    """
    Get the states dictionary from the DBN.
    """
    return dbn.states

# DBN_manipulation
def add_dbn_cpds(dbn: DBN, *cpds: TabularCPD):
    """
    Adds one or more CPDs to the DBN.
    """
    dbn.add_cpds(*cpds)

def add_dbn_edge(dbn: DBN, u: str, v: str):
    """
    Adds an edge from node u to v in the DBN.
    """
    dbn.add_edge(u, v)

def add_dbn_node(dbn: DBN, node: str):
    """
    Adds a node to the DBN.
    """
    dbn.add_node(node)


def remove_dbn_cpds(dbn: DBN, *cpds: TabularCPD):
    """
    Removes the given CPDs from the DBN.
    """
    dbn.remove_cpds(*cpds)

def remove_dbn_nodes(dbn: DBN, nodes: Union[str, List[str]]):
    """
    Removes one or more nodes and their associated edges and CPDs.

    Args:
        dbn (DBN): The DiscreteBayesianNetwork model to modify.
        nodes (Union[str, List[str]]): A single node name or a list of node names to remove.
    """
    if isinstance(nodes, str):
        nodes = [nodes]
    dbn.remove_nodes_from(nodes)

def add_cpd(
    dbn: DBN,
    node: str,
    cpd_to_add: Optional[TabularCPD] = None,
    generate: Optional[Literal["uniform", "random"]] = None,
    node_card: Optional[int] = None,
    parent_cards: Optional[Dict[str, int]] = None,
    seed: Optional[int] = None
):
    """
    Adds a single CPD to a node in the DBN, either by providing it directly
    or by generating it automatically using pgmpy's methods.

    This function will automatically remove an existing CPD for the specified node
    before adding the new one.

    Args:
        dbn (DBN): The DiscreteBayesianNetwork model to modify.
        node (str): The node to which the CPD will be added.
        cpd_to_add (TabularCPD, optional): A pre-constructed TabularCPD object to add.
        generate (str, optional): If cpd_to_add is not provided, specifies how to generate the CPD.
                                  Must be one of 'uniform' or 'random'.
        node_card (int, optional): The cardinality (number of states) of the node. Required if `generate` is used.
        parent_cards (Dict[str, int], optional): A dictionary mapping parent names to their cardinalities.
                                                If not provided, they are inferred from the model.
        seed (int, optional): Random seed for reproducibility when `generate='random'`.
    """
    # Remove existing CPD for the node to prevent errors
    if node in [cpd.variable for cpd in dbn.cpds]:
        dbn.remove_cpds(node)

    if cpd_to_add is not None:
        dbn.add_cpds(cpd_to_add)
        return

    if generate:
        if not node_card:
            raise ValueError("node_card must be provided when generating a CPD.")

        parents = list(dbn.get_parents(node))
        
        if not parent_cards:
            parent_cards = {p: dbn.get_cardinality(p) for p in parents}
        
        cardinalities = {node: node_card, **parent_cards}

        if generate == 'uniform':
            evidence_card = [parent_cards[p] for p in parents]
            num_cols = int(np.prod(evidence_card)) if evidence_card else 1
            values = np.full((node_card, num_cols), 1.0 / node_card)
            new_cpd = TabularCPD(
                variable=node,
                variable_card=node_card,
                values=values.tolist(),
                evidence=parents if parents else None,
                evidence_card=evidence_card if evidence_card else None
            )
        elif generate == 'random':
            # Use pgmpy's built-in random CPD generator
            new_cpd = TabularCPD.get_random(
                variable=node,
                evidence=parents,
                cardinality=cardinalities,
                seed=seed
            )
        else:
            raise ValueError("generate must be either 'uniform' or 'random'.")

        dbn.add_cpds(new_cpd)
    else:
        raise ValueError("Either cpd_to_add must be provided or 'generate' must be specified.")

# DBN_query
def check_dbn_model_validity(dbn: DBN) -> bool:
    """
    Checks whether the DBN model is valid.

    Returns:
    - True if:
        1. Each CPD sums to 1.
        2. Each CPD is consistent with node's parents.
    - False otherwise.
    """
    return dbn.check_model()

def is_dbn_independence_map(dbn: DBN) -> bool:
    """
    Checks if the DBN is an I-map (independency map).

    Returns:
    - True if DBN satisfies the independencies implied by the graph.
    """
    return dbn.is_imap()
