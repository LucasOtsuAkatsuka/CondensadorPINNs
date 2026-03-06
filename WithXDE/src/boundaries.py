import numpy as np

def boundary_bottom(X, on_boundary):
    """
    Identifica se estamos no fundo das torres ou na entrada do condensador
    """
    return on_boundary and np.isclose(X[0], 0.0)

def boundary_top(X, on_boundary):
    """
    Identifica se estamos no topo das torres ou na saída do condensador.
    """
    return on_boundary and np.isclose(X[0], 1.0)