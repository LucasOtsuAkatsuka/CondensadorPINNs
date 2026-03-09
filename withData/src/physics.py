import deepxde as dde
import torch
from src import config as cfg

# =======================================================
# A MUDANÇA: O PARÂMETRO OCULTO DE DESGASTE
# Damos um palpite inicial propositadamente errado (ex: 1.5)
# =======================================================
ky_am_var = dde.Variable(1.5)

def Y_sat(T_L):
    """Curva de saturação da água-ar."""
    return 0.01 + 0.015 * T_L

def pde_system(X, y):
    """
    Retorna as 5 Equações Diferenciais (1 do Condensador + 4 da Torre)
    """
    Tc = y[:, 0:1]
    TL = y[:, 1:2]
    TG = y[:, 2:3]
    Yw = y[:, 3:4]
    Lw = y[:, 4:5]
    
    # Derivadas (Autograd)
    dTc_ds = dde.grad.jacobian(y, X, i=0, j=0)
    dTc_dt = dde.grad.jacobian(y, X, i=0, j=1)
    
    dTL_ds = dde.grad.jacobian(y, X, i=1, j=0)
    dTG_ds = dde.grad.jacobian(y, X, i=2, j=0)
    dYw_ds = dde.grad.jacobian(y, X, i=3, j=0)
    dLw_ds = dde.grad.jacobian(y, X, i=4, j=0)
    
    # EDO do Condensador
    res_cond = dTc_dt + cfg.V_C * dTc_ds - cfg.ALPHA_C * (cfg.T_SAT_VAPOR - Tc)
    
    # Parâmetros da Torre (Usando a Variável Treinável 'ky_am_var')
    hg_ah = cfg.TORRE_PARAMS['h_g_ah']
    gb    = cfg.TORRE_PARAMS['G_B']
    Ys = Y_sat(TL)
    
    res_Yw = dYw_ds - (ky_am_var / gb) * (Ys - Yw)
    res_Lw = dLw_ds - ky_am_var * (Ys - Yw)
    
    num_TG = hg_ah*(TL - TG) + ky_am_var*(Ys - Yw)*cfg.C_PV*(TL - TG)
    den_TG = gb * (cfg.C_PA + Yw * cfg.C_PV)
    res_TG = dTG_ds - (num_TG / den_TG)
    
    dHg_ds = cfg.C_PA * dTG_ds + dYw_ds * (cfg.H_VAP + cfg.C_PV * TG) + Yw * cfg.C_PV * dTG_ds
    res_TL = dTL_ds - (gb * dHg_ds - cfg.C_PW * TL * dLw_ds) / (Lw * cfg.C_PW + 1e-4)
    
    return [res_cond, res_Yw, res_Lw, res_TG, res_TL]