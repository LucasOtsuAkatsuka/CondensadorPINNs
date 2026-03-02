import torch
from config.py import C_PA, C_PV, H_VAP

# =========================================================================
# Funções de Termodinâmica e Psicrometria
# =========================================================================

def Y_sat(T_L):
    """
    Aproximação suave da curva de saturação (razão de umidade vs temperatura).
    Essencial para garantir a diferenciabilidade (smoothness) exigida pelas PINNs.
    """
    return 0.1 + 0.5 * torch.exp(2.0 * T_L)

def H_G_entalpia(T_G, Y_w):
    """
    Cálculo da entalpia específica da mistura gás/vapor do ar.
    H_G = c_p,a * T_G + Y_w * (h_fg + c_p,v * T_G)
    """
    return C_PA * T_G + Y_w * (H_VAP + C_PV * T_G)