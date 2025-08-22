
import pandas as pd
from typing import Any, Dict, Optional, List, Union, Tuple

# Import all the necessary estimators directly from pgmpy
from pgmpy.estimators import (
    PC,
    GES,
    HillClimbSearch,
    TreeSearch,
    MmhcEstimator,
    ExhaustiveSearch,
)
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.base import DAG, PDAG # Keep for internal conversion if needed
from pgmpy.metrics import SHD, correlation_score, structure_score
import networkx as nx

def learn_structure(
    data: pd.DataFrame,
    algorithm: str,
    true_graph: Optional[DiscreteBayesianNetwork] = None,
    metrics_to_compute: Optional[List[str]] = None,
    **kwargs: Any
) -> Union[DiscreteBayesianNetwork, Tuple[DiscreteBayesianNetwork, Dict[str, Any]]]:
    """
    Learns the structure of a Bayesian Network and optionally evaluates it against a true graph.

    Args:
        data (pd.DataFrame): The dataset for structure learning.
        algorithm (str): The learning algorithm to use. 
                         Supported: 'pc', 'ges', 'hillclimb', 'treesearch', 'mmhc', 'exhaustive'.
        true_graph (pgmpy.models.DiscreteBayesianNetwork, optional): The ground truth graph structure.
            If provided, evaluation metrics will be computed.
        metrics_to_compute (List[str], optional): A list of metric names to compute if `true_graph` is provided.
            Supported: 'shd', 'correlation_score', 'structure_score'.
            If None, all applicable metrics will be computed.
        **kwargs: Additional keyword arguments to be passed to the specific algorithm's estimate method
                  or evaluation metrics.

    Returns:
        Union[pgmpy.models.DiscreteBayesianNetwork, Tuple[pgmpy.models.DiscreteBayesianNetwork, Dict[str, Any]]]:
            If `true_graph` is None, returns the learned DiscreteBayesianNetwork.
            If `true_graph` is provided, returns a tuple containing the learned DiscreteBayesianNetwork
            and a dictionary of evaluation metrics.
    """
    algorithm = algorithm.lower()
    
    estimator = None
    algo_kwargs = {k: v for k, v in kwargs.items() if k not in [
        'correlation_test', 'correlation_significance_level', 'structure_scoring_method'
    ]}

    if algorithm == 'pc':
        estimator = PC(data)
        if 'return_type' not in algo_kwargs:
            algo_kwargs['return_type'] = 'dag'
    elif algorithm == 'ges':
        estimator = GES(data)
    elif algorithm == 'hillclimb':
        estimator = HillClimbSearch(data)
    elif algorithm == 'treesearch':
        estimator = TreeSearch(data)
    elif algorithm == 'mmhc':
        estimator = MmhcEstimator(data)
    elif algorithm == 'exhaustive':
        scoring_method = algo_kwargs.pop('scoring_method', 'k2')
        estimator = ExhaustiveSearch(data, scoring_method=scoring_method)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}.")

    estimated_model_dag = estimator.estimate(**algo_kwargs)

    if isinstance(estimated_model_dag, PDAG):
        estimated_model_dag = DAG(estimated_model_dag.edges())

    learned_graph = DiscreteBayesianNetwork(estimated_model_dag.edges())
    learned_graph.add_nodes_from(estimated_model_dag.nodes())

    if true_graph is not None:
        metrics = {}

        if metrics_to_compute is None:
            metrics_to_compute = ['shd', 'correlation_score', 'structure_score']

        all_data_nodes = sorted(list(data.columns))
        nx_learned_graph = nx.DiGraph()
        nx_learned_graph.add_nodes_from(all_data_nodes)
        nx_learned_graph.add_edges_from(learned_graph.edges())
        nx_true_graph = nx.DiGraph()
        nx_true_graph.add_nodes_from(all_data_nodes)
        nx_true_graph.add_edges_from(true_graph.edges())

        if 'shd' in metrics_to_compute:
            metrics['structural_hamming_distance'] = SHD(nx_learned_graph, nx_true_graph)

        if 'correlation_score' in metrics_to_compute:
            metrics['correlation_score'] = correlation_score(
                model=learned_graph,
                data=data,
                test=kwargs.get('correlation_test', 'chi_square'),
                significance_level=kwargs.get('correlation_significance_level', 0.01)
            )

        if 'structure_score' in metrics_to_compute:
            metrics['structure_score'] = structure_score(
                model=learned_graph,
                data=data,
                scoring_method=kwargs.get('structure_scoring_method', 'bic-d')
            )
        
        return learned_graph, metrics
    else:
        return learned_graph
