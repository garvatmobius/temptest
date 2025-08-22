import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork as DBN
from pgmpy.utils import get_example_model


def simulate_dbn_samples( 
    model: DBN,
    n_samples: int,
    do: dict = None,
    evidence: dict = None,
    virtual_evidence: list = None,
    virtual_intervention: list = None,
    include_latents: bool = False,
    partial_samples: pd.DataFrame = None,
    seed: int = None,
    show_progress: bool = False,
    missing_prob: float = None,
    return_full: bool = False
) -> pd.DataFrame:
    """
    Simulates samples from a Discrete Bayesian Network (DBN) using pgmpy's sampling method.

    Parameters:
    - model:      DiscreteBayesianNetwork
        Either a string (e.g., "cancer") or a DiscreteBayesianNetwork instance.
    - n_samples: int
        Number of samples to generate.
    - do: dict, optional
        Do-intervention specification, e.g. {"A": 1}.
    - evidence: dict, optional
        Hard evidence to condition on.
    - virtual_evidence: list, optional
        Soft evidence for Bayesian inference.
    - virtual_intervention: list, optional
        Soft do-intervention information.
    - include_latents: bool, optional
        Whether to include latent variables in the output.
    - partial_samples: pd.DataFrame, optional
        Partial sample observations.
    - seed: int, optional
        Random seed for reproducibility.
    - show_progress: bool, optional
        Whether to show a progress bar during simulation.
    - missing_prob: float, optional
        Probability of randomly masking values as missing.
    - return_full: bool, optional
        Whether to return full internal data including latent/auxiliary columns.

    Returns:
    - pd.DataFrame
        Simulated samples as a DataFrame.
    """

    return model.simulate(
        n_samples=n_samples,
        do=do,
        evidence=evidence,
        virtual_evidence=virtual_evidence,
        virtual_intervention=virtual_intervention,
        include_latents=include_latents,
        partial_samples=partial_samples,
        seed=seed,
        show_progress=show_progress,
        missing_prob=missing_prob,
        return_full=return_full
    )
