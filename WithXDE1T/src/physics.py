import deepxde as dde
import torch
from src import config as cfg

def Y_sat(T_L):
    """Curva de saturação da água-ar."""
    return 0.1 + 0.05 * torch.exp(T_L)

def pde_system(X, y):
    """
    X - matriz de entradas [s, t]
    y - matriz de saídas da rede (5 variáveis: 1 Condensador + 4 da Torre Única).
    Retorna a lista de resíduos
    """
    # EDP do Condensador
    Tc = y[:, 0:1]
    dTc_ds = dde.grad.jacobian(y, X, i=0, j=0)
    dTc_dt = dde.grad.jacobian(y, X, i=0, j=1)
    
    res_cond = dTc_dt + cfg.V_C * dTc_ds - cfg.ALPHA_C * (cfg.T_SAT_VAPOR - Tc)
    
    # EDOs espaciais da Torre Única
    TL = y[:, 1:2]
    TG = y[:, 2:3]
    Yw = y[:, 3:4]
    Lw = y[:, 4:5]
    
    # Derivadas em relação ao espaço s
    dTL_ds = dde.grad.jacobian(y, X, i=1, j=0)
    dTG_ds = dde.grad.jacobian(y, X, i=2, j=0)
    dYw_ds = dde.grad.jacobian(y, X, i=3, j=0)
    dLw_ds = dde.grad.jacobian(y, X, i=4, j=0)
    
    ky_am = cfg.TORRE_PARAMS['k_y_am']
    hg_ah = cfg.TORRE_PARAMS['h_g_ah']
    gb    = cfg.TORRE_PARAMS['G_B']
    
    Ys = Y_sat(TL)
    
    # Equações de Jayaweera e Restrepo-Reyes
    res_Yw = dYw_ds - (ky_am / gb) * (Ys - Yw)
    res_Lw = dLw_ds - ky_am * (Ys - Yw)
    
    num_TG = hg_ah*(TL - TG) + ky_am*(Ys - Yw)*cfg.C_PV*(TL - TG)
    den_TG = gb * (cfg.C_PA + Yw * cfg.C_PV)
    res_TG = dTG_ds - (num_TG / den_TG)
    
    # Entalpia do gás via autograd/jacobian
    dHg_ds = cfg.C_PA * dTG_ds + dYw_ds * (cfg.H_VAP + cfg.C_PV * TG) + Yw * cfg.C_PV * dTG_ds
    res_TL = dTL_ds - (gb * dHg_ds - cfg.C_PW * TL * dLw_ds) / (Lw * cfg.C_PW + 1e-4)
    
    # Retorna os 5 resíduos a serem zerados pela rede neural
    return [res_cond, res_Yw, res_Lw, res_TG, res_TL]