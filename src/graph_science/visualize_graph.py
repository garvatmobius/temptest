from pgmpy.models import DiscreteBayesianNetwork

def visualize_graph(model: DiscreteBayesianNetwork, basename: str, layout: str = 'dot'):
    """
    Saves a visualization of the model's structure and prints its CPDs.

    Args:
        model (DiscreteBayesianNetwork): The Bayesian Network model to visualize.
        basename (str): The base name for the output file (e.g., 'my_model').
                      The graph will be saved as 'my_model.svg'.
        layout (str): The Graphviz layout engine to use (e.g., 'dot', 'neato', 'circo').
    """
    # 1. Save the graph structure to an SVG file
    filename = f"{basename}.svg"
    try:
        g = model.to_graphviz()
        g.draw(filename, prog=layout)
        print(f"Graph structure saved to {filename}")
    except ImportError:
        print("Could not save graph image. pygraphviz is required. Please install it.")
    except Exception as e:
        print(f"An error occurred during graph visualization: {e}")

    # 2. Print the CPDs to the console
    print("\nConditional Probability Distributions (CPDs):")
    if hasattr(model, 'cpds') and model.cpds:
        for cpd in model.cpds:
            print(f"\nCPD for {cpd.variable}:")
            print(cpd)
    else:
        print("No CPDs found in the model. The model only contains the structure.")