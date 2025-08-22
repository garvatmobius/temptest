# graphSciencesV1 Toolkit Documentation

## Overview

`graphSciencesV1` toolkit is a collection of user-friendly functions for creating, learning, and analyzing Bayesian Networks. The toolkit is designed to provide a complete and intuitive workflow for common tasks in probabilistic graphical models.

## Core Functionalities


### 1. `create_DBN.py`

*   **Purpose**: This is the primary entry point for creating a `DiscreteBayesianNetwork` object.
*   **Functionality**: It provides a single, flexible function `create_dbn` that can:
    *   Generate a random network structure.
    *   Load a network from a file (e.g., BIF, UAI formats).
    *   Construct a network manually from a list of nodes and edges.
    *   Optionally, it can also generate and attach random or uniform CPDs to the created structure.

### 2. `learn_structure.py`

*   **Purpose**: To discover the causal structure of a Bayesian Network from data.
*   **Functionality**: The `learn_structure` function takes a dataset and an algorithm name (e.g., `'pc'`, `'ges'`) and returns the learned graph structure. It also has a powerful built-in evaluation feature:
    *   If a ground truth graph is provided, it will automatically compute and return evaluation metrics (like SHD and correlation scores) alongside the learned graph.
    *   The user can specify which metrics to compute.

### 3. `learn_parameterized_DBN.py`

*   **Purpose**: To learn the Conditional Probability Distributions (CPDs) for a given network structure from data.
*   **Functionality**: The `learn_dbn_parameters` function takes a model with a defined structure and a dataset. It then uses one of several available algorithms (`MLE`, `Bayesian`, `EM`) to estimate the CPDs and returns a fully parameterized model, along with a log-likelihood score.

### 4. `generate_synthetic_data.py`

*   **Purpose**: To generate new data points from a fully parameterized model.
*   **Functionality**: The `simulate_dbn_samples` function takes a `DiscreteBayesianNetwork` that has its CPDs defined and generates a specified number of synthetic samples. This is useful for testing, validation, and data augmentation.

### 5. `visualize_graph.py`

*   **Purpose**: To inspect and visualize the structure and parameters of a Bayesian Network.
*   **Functionality**: The `visualize_graph` function takes a model and saves its structure as an SVG image. It also prints the model's CPDs (if they exist) to the console for easy inspection.


### 6. `utils.py`

*   **Purpose**: Provides a collection of helper functions to simplify common interactions with `DiscreteBayesianNetwork` objects.
*   **Functionality**: This file contains simple, direct wrappers around common `pgmpy` methods for tasks such as adding/removing nodes, adding/removing CPDs, getting model properties (like cardinality or a Markov blanket), and checking model validity. These utilities are used by the other functions in the toolkit and are also available for direct use.

## Typical Workflow

A user would typically follow these steps:

1.  **Create or Learn Structure**: Either create a model structure manually using `create_DBN` or learn it from data using `learn_structure`.
2.  **Learn Parameters**: Use `learn_dbn_parameters` with the model structure from step 1 and a dataset to get a fully parameterized model.
3.  **Analyze and Use**: 
    *   Visualize the final model with `visualize_graph`.
    *   Generate new data from it using `simulate_dbn_samples`.
    *   (Future) Pass the model to an inference engine to ask probabilistic or causal questions.

---

## Requirements

To use this toolkit, you need to install the following Python libraries. You can install them using pip:

```
pgmpy==1.0.0
pandas==2.3.0
numpy==2.3.1
pygraphviz==1.14
joblib==1.5.1
networkx==3.5
opt-einsum==3.4.0
pyro-ppl==1.9.1
scikit-learn==1.7.0
scipy==1.16.0
statsmodels==0.14.5
torch==2.7.1
tqdm==4.67.1
```

## For detailed description of each method, refer to this: https://mobiusdtaas.atlassian.net/wiki/x/LgDZp
