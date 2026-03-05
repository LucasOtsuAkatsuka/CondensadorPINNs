import numpy as np

# =========================================================================
# Condições de Contorno (Limites Físicos)
# =========================================================================

def boundary_bottom(X, on_boundary):
    """
    Identifica se estamos no Fundo das Torres ou na Entrada do Condensador.
    Em DeepXDE, o espaço 's' é a coordenada X[0].
    """
    return on_boundary and np.isclose(X[0], 0.0)

def boundary_top(X, on_boundary):
    """
    Identifica se estamos no Topo das Torres ou na Saída do Condensador.
    """
    return on_boundary and np.isclose(X[0], 1.0)