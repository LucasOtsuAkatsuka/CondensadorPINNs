import torch
from src import config as cfg
from src.physics import Y_sat, H_G_entalpia

# =========================================================================
# Computação dos Resíduos e Função de Perda (Loss)
# =========================================================================

def compute_loss(modelo_cond, modelo_torres):
    """
    Calcula a função de perda (loss) informada pela física.
    """
    N_pontos = 1500
    
    x = torch.rand((N_pontos, 1), requires_grad=True, device=cfg.DEVICE) * cfg.L_c
    z = torch.rand((N_pontos, 1), requires_grad=True, device=cfg.DEVICE) * cfg.Z_T
    t = torch.rand((N_pontos, 1), requires_grad=True, device=cfg.DEVICE) * cfg.T_MAX
    
    # EDP DO CONDENSADOR
    xt = torch.cat([x, t], dim=1)
    T_c = modelo_cond(xt)
    
    dTc_dt = torch.autograd.grad(T_c, t, grad_outputs=torch.ones_like(T_c), create_graph=True)[0]
    dTc_dx = torch.autograd.grad(T_c, x, grad_outputs=torch.ones_like(T_c), create_graph=True)[0]
    
    res_cond = dTc_dt + cfg.V_C * dTc_dx - cfg.ALPHA_C * (cfg.T_SAT_VAPOR - T_c)
    loss_cond_pde = torch.mean(res_cond**2)

    # EDOs DAS TORRES
    zt = torch.cat([z, t], dim=1)
    out_torres = modelo_torres(zt)
    loss_torres_ode = 0
    
    for i in range(3):
        T_L = out_torres[:, i*4 + 0: i*4 + 1]  
        T_G = out_torres[:, i*4 + 1: i*4 + 2]  
        Y_w = out_torres[:, i*4 + 2: i*4 + 3]  
        L_w = out_torres[:, i*4 + 3: i*4 + 4]  
        
        dT_L_dz = torch.autograd.grad(T_L, z, grad_outputs=torch.ones_like(T_L), create_graph=True)[0]
        dT_G_dz = torch.autograd.grad(T_G, z, grad_outputs=torch.ones_like(T_G), create_graph=True)[0]
        dY_w_dz = torch.autograd.grad(Y_w, z, grad_outputs=torch.ones_like(Y_w), create_graph=True)[0]
        dL_w_dz = torch.autograd.grad(L_w, z, grad_outputs=torch.ones_like(L_w), create_graph=True)[0]
        
        ky_am = cfg.TORRES_PARAMS[i]['k_y_am']
        hg_ah = cfg.TORRES_PARAMS[i]['h_g_ah']
        gb    = cfg.TORRES_PARAMS[i]['G_B']
        
        Y_s = Y_sat(T_L) 
        
        res_Yw = dY_w_dz - (ky_am / gb) * (Y_s - Y_w)
        res_Lw = dL_w_dz - ky_am * (Y_s - Y_w)
        
        numerador_TG = hg_ah*(T_L - T_G) + ky_am*(Y_s - Y_w)*cfg.C_PV*(T_L - T_G)
        denominador_TG = gb * (cfg.C_PA + Y_w * cfg.C_PV)
        res_TG = dT_G_dz - (numerador_TG / denominador_TG)
        
        H_g = H_G_entalpia(T_G, Y_w)
        dH_g_dz = torch.autograd.grad(H_g, z, grad_outputs=torch.ones_like(H_g), create_graph=True)[0]
        
        res_TL = dT_L_dz - (gb * dH_g_dz - cfg.C_PW * T_L * dL_w_dz) / (L_w * cfg.C_PW + 1e-4)
        
        loss_torres_ode += torch.mean(res_Yw**2 + res_Lw**2 + res_TG**2 + res_TL**2)

    # CONDITIONAL BOUNDARIES (BVP)
    z_0 = torch.zeros_like(t); zt_0 = torch.cat([z_0, t], dim=1)
    out_0 = modelo_torres(zt_0)
    
    z_top = torch.ones_like(t) * cfg.Z_T; zt_top = torch.cat([z_top, t], dim=1)
    out_top = modelo_torres(zt_top)
    
    x_Lc = torch.ones_like(t) * cfg.L_c; xt_Lc = torch.cat([x_Lc, t], dim=1)
    Tc_out = modelo_cond(xt_Lc)
    
    x_0 = torch.zeros_like(t); xt_0 = torch.cat([x_0, t], dim=1)
    Tc_in = modelo_cond(xt_0)
    
    loss_bc = 0
    soma_L_0 = 0
    soma_L_T = 0
    
    for i in range(3):
        T_L_top = out_top[:, i*4+0:i*4+1]
        L_w_top = out_top[:, i*4+3:i*4+4]
        
        T_L_0 = out_0[:, i*4+0:i*4+1]
        T_G_0 = out_0[:, i*4+1:i*4+2]
        Y_w_0 = out_0[:, i*4+2:i*4+3]
        L_w_0 = out_0[:, i*4+3:i*4+4]
        
        loss_bc += torch.mean((T_L_top - Tc_out)**2)
        loss_bc += torch.mean((L_w_top - cfg.TORRES_PARAMS[i]['L_in'])**2)
        
        loss_bc += torch.mean((T_G_0 - cfg.T_G_AMB)**2)
        loss_bc += torch.mean((Y_w_0 - cfg.Y_W_AMB)**2)
        
        soma_L_0 += L_w_0
        soma_L_T += L_w_0 * T_L_0

    T_mistura = soma_L_T / (soma_L_0 + 1e-4)
    loss_acoplamento = torch.mean((Tc_in - T_mistura)**2)

    loss_total = loss_cond_pde + loss_torres_ode + 10 * loss_bc + 10 * loss_acoplamento
    
    return loss_total, loss_cond_pde.item(), loss_torres_ode.item()