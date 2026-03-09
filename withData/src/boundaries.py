import numpy as np

def boundary_bottom(X, on_boundary):
    """
    Identifica o fundo da torre ou entrada do condensador (Z = 0)
    """
    return on_boundary and np.isclose(X[0], 0.0)

def boundary_top(X, on_boundary):
    """
    Identifica o topo da torre ou saída do condensador (Z = 1)
    """
    return on_boundary and np.isclose(X[0], 1.0)