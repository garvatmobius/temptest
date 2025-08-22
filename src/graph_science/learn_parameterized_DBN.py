from typing import Any, Dict, List, Optional, Union, Literal

import random
import copy
import numpy as np
import pandas as pd

from pgmpy.models.DiscreteBayesianNetwork import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator, ExpectationMaximization
from pgmpy.metrics import log_likelihood_score


# =============================================================================================
# learn_dbn_parameters: single-function wrapper (pgmpy-only)
# =============================================================================================

def learn_dbn_parameters(
    model: DiscreteBayesianNetwork,
    data: pd.DataFrame,
    *,
    # Which algorithm to use
    algorithm: Literal["mle", "bayesian", "em"] = "mle",

    # ---------------- Bayesian Estimation ----------------
    prior_type: Optional[str] = None,   # {"dirichlet", "BDeu", "K2"}
    pseudo_counts: Optional[Union[int, Dict[str, np.ndarray]]] = None,
    equivalent_sample_size: Optional[Union[int, Dict[str, int]]] = None,

    # ---------------- Common / performance ----------------
    n_jobs: int = 1,        # used where supported
    weighted: bool = False, # if True, data must contain a _weight column

    # ---------------- EM options ----------------
    state_names: Optional[Dict[str, List[str]]] = None,
    latent_card: Optional[Dict[str, int]] = None,
    max_iter: int = 100,
    atol: float = 1e-8,
    batch_size: int = 1000,
    seed: Optional[int] = None,
    init_cpds: Optional[Union[str, Dict[str, TabularCPD]]] = None,  # {"uniform","random"} or dict
    show_progress: bool = True,

    # ---------------- Output controls ----------------
    attach_to_model: bool = True,  # if False, model is left untouched; CPDs still returned
    validate: bool = True,         # calls model.check_model() after learning
) -> Dict[str, Any]:
    """
    Learn/estimate CPDs for a given DiscreteBayesianNetwork using pgmpy.
    Returns a dict with the learned CPDs and log-likelihood metrics.

    Parameters
    ----------
    model : DiscreteBayesianNetwork
        The network structure (and any existing CPDs) to learn parameters for.
    data : pandas.DataFrame
        Observed data. If `weighted=True`, provide a `_weight` column with row weights.
    algorithm : {"mle", "bayesian", "em"}
        Which parameter learning algorithm to use.

    Bayesian-specific
    -----------------
    prior_type : {"dirichlet", "BDeu", "K2"}
        Prior to use in BayesianEstimator. "K2" is shorthand for Dirichlet with all ones.
    pseudo_counts : int | dict
        Dirichlet hyperparameters. If int, applies uniformly to all CPD entries.
    equivalent_sample_size : int | dict
        For BDeu; translated to uniform pseudo-counts internally.

    EM-specific
    -----------
    state_names : dict[var, list[state]]
    latent_card : dict[latent_var, cardinality]
    max_iter : int
    atol : float
    batch_size : int
    seed : int | None
    init_cpds : {"uniform","random"} | dict[var, TabularCPD]
    show_progress : bool

    Evaluation
    ---------
    Always computes the dataset log-likelihood of the model under the **learned** CPDs
    and returns it as `result["metrics"]["log_likelihood"]`.

    Returns
    -------
    {
      "model": DiscreteBayesianNetwork,
      "cpds": list[TabularCPD],
      "metrics": {
          "log_likelihood": float
      }
    }
    """

    # ---------------- Pre-checks ----------------
    if weighted and "_weight" not in data.columns:
        raise ValueError("weighted=True but '_weight' column not found in data")

    # Reproducibility for EM/random inits
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    learned_cpds: List[TabularCPD]
    algo = algorithm.lower()

    # ---------------- Dispatch per algorithm ----------------
    if algo == "mle":
        # Constructor kwargs differ across pgmpy versions; try weighted if supported.
        try:
            est = MaximumLikelihoodEstimator(model, data, weighted=weighted)  # type: ignore[call-arg]
        except TypeError:
            est = MaximumLikelihoodEstimator(model, data)
        # get_parameters typically doesn't take kwargs; keep it simple
        learned_cpds = est.get_parameters()

    elif algo == "bayesian":
        est = BayesianEstimator(model, data)
        pt = (prior_type or "BDeu").lower()
        kwargs: Dict[str, Any] = {}
        if pt == "k2":
            pt = "dirichlet"
            if pseudo_counts is None:
                kwargs["pseudo_counts"] = 1
        if pseudo_counts is not None:
            kwargs["pseudo_counts"] = pseudo_counts
        if equivalent_sample_size is not None:
            kwargs["equivalent_sample_size"] = equivalent_sample_size
        # Some pgmpy versions accept n_jobs/weighted in get_parameters; try gracefully.
        try:
            learned_cpds = est.get_parameters(prior_type=pt, n_jobs=n_jobs, weighted=weighted, **kwargs)  # type: ignore[call-arg]
        except TypeError:
            try:
                learned_cpds = est.get_parameters(prior_type=pt, n_jobs=n_jobs, **kwargs)  # type: ignore[call-arg]
            except TypeError:
                learned_cpds = est.get_parameters(prior_type=pt, **kwargs)

    elif algo == "em":
        em = ExpectationMaximization(model, data)
        em_kwargs = {
            "latent_card": latent_card,
            "max_iter": max_iter,
            "atol": atol,
            "n_jobs": n_jobs,
            "batch_size": batch_size,
            "seed": seed,
            "show_progress": show_progress,
        }
        if init_cpds is not None:
            em_kwargs["init_cpds"] = init_cpds
        learned_cpds = em.get_parameters(**em_kwargs)

    else:
        raise ValueError("algorithm must be one of {'mle','bayesian','em'}")

    # ---------------- Attach to model (optional) ----------------
    if attach_to_model:
        existing = {getattr(c, "variable", None) for c in getattr(model, "cpds", [])}
        for cpd in learned_cpds:
            if cpd.variable in existing and hasattr(model, "remove_cpds"):
                try:
                    model.remove_cpds(cpd.variable)
                except Exception:
                    pass
        model.add_cpds(*learned_cpds)

    if validate and hasattr(model, "check_model"):
        model.check_model()

    result: Dict[str, Any] = {"model": model, "cpds": learned_cpds}

    # ---------------- Evaluation (always) ----------------
    # Compute LL for the model under the learned CPDs. If we didn't attach to the
    # original model, compute on a temporary copy.
    if attach_to_model:
        target_model = model
    else:
        target_model = copy.deepcopy(model)
        if getattr(target_model, "cpds", []):
            try:
                target_model.remove_cpds(*target_model.cpds)
            except Exception:
                pass
        target_model.add_cpds(*learned_cpds)
        if validate and hasattr(target_model, "check_model"):
            target_model.check_model()

    ll = float(log_likelihood_score(target_model, data))
    result["metrics"] = {"log_likelihood": ll}

    return result


# ----------------------------------------
# Example usage (commented)
# ----------------------------------------
# df = ...  # pandas DataFrame with observed data
# # MLE
# res = learn_dbn_parameters(model, df, algorithm="mle")
# # Bayesian BDeu
# res = learn_dbn_parameters(model, df, algorithm="bayesian", prior_type="BDeu", equivalent_sample_size=10)
# # EM with latent
# res = learn_dbn_parameters(model, df, algorithm="em", latent_card={"Z": 2}, max_iter=200, init_cpds="uniform")
