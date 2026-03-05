import deepxde as dde
import torch
from src import config as cfg

# =========================================================================
# Definição das Leis Termodinâmicas (DeepXDE Backend)
# =========================================================================

def Y_sat(T_L):
    """Curva suave de saturação da interface água-ar."""
    return 0.1 + 0.5 * torch.exp(2.0 * T_L)

def pde_system(X, y):
    """
    X: Matriz de Entradas [s, t] (s = espaço, t = tempo).
    y: Matriz de Saídas da Rede (13 variáveis: 1 Condensador + 4x3 Torres).
    Retorna a lista de resíduos (o DeepXDE força tudo isto a zero).
    """
    # 1. EDP do Condensador (Variável no índice 0)
    Tc = y[:, 0:1]
    dTc_ds = dde.grad.jacobian(y, X, i=0, j=0) 
    dTc_dt = dde.grad.jacobian(y, X, i=0, j=1) 
    
    res_cond = dTc_dt + cfg.V_C * dTc_ds - cfg.ALPHA_C * (cfg.T_SAT_VAPOR - Tc)
    residuos = [res_cond]
    
    # 2. EDOs Espaciais das 3 Torres
    for i in range(3):
        idx = 1 + (i * 4) 
        
        TL = y[:, idx:idx+1]
        TG = y[:, idx+1:idx+2]
        Yw = y[:, idx+2:idx+3]
        Lw = y[:, idx+3:idx+4]
        
        # Derivadas em relação ao espaço 's' (i.e., d(*)/ds)
        dTL_ds = dde.grad.jacobian(y, X, i=idx, j=0)
        dTG_ds = dde.grad.jacobian(y, X, i=idx+1, j=0)
        dYw_ds = dde.grad.jacobian(y, X, i=idx+2, j=0)
        dLw_ds = dde.grad.jacobian(y, X, i=idx+3, j=0)
        
        ky_am = cfg.TORRES_PARAMS[i]['k_y_am']
        hg_ah = cfg.TORRES_PARAMS[i]['h_g_ah']
        gb    = cfg.TORRES_PARAMS[i]['G_B']
        
        Ys = Y_sat(TL)
        
        # Equações de Jayaweera / Restrepo-Reyes
        res_Yw = dYw_ds - (ky_am / gb) * (Ys - Yw)
        res_Lw = dLw_ds - ky_am * (Ys - Yw)
        
        num_TG = hg_ah*(TL - TG) + ky_am*(Ys - Yw)*cfg.C_PV*(TL - TG)
        den_TG = gb * (cfg.C_PA + Yw * cfg.C_PV)
        res_TG = dTG_ds - (num_TG / den_TG)
        
        # Entalpia do gás (Regra da Cadeia aplicada via autograd/jacobian)
        dHg_ds = cfg.C_PA * dTG_ds + dYw_ds * (cfg.H_VAP + cfg.C_PV * TG) + Yw * cfg.C_PV * dTG_ds
        res_TL = dTL_ds - (gb * dHg_ds - cfg.C_PW * TL * dLw_ds) / (Lw * cfg.C_PW + 1e-4)
        
        residuos.extend([res_Yw, res_Lw, res_TG, res_TL])
        
    return residuos