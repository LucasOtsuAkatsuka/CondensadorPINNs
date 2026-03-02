import torch
from config import *
from physics import Y_sat, H_G_entalpia

# =========================================================================
# Computação dos Resíduos e Função de Perda (Loss)
# =========================================================================

def compute_loss(modelo_cond, modelo_torres):
    """
    Calcula a função de perda (loss) informada pela física, compondo:
    - Resíduos da EDP do Condensador
    - Resíduos das EDOs das 3 Torres de Arrefecimento
    - Condições de Contorno e Acoplamento (BVP)
    """
    N_pontos = 1500
    
    # Colocation Points - Malhas Aleatórias para treino contínuo
    x = torch.rand((N_pontos, 1), requires_grad=True, device=DEVICE) * L_c
    z = torch.rand((N_pontos, 1), requires_grad=True, device=DEVICE) * Z_T
    t = torch.rand((N_pontos, 1), requires_grad=True, device=DEVICE) * T_MAX
    
    # ----------------------------------------------------
    # 1. EDP DO CONDENSADOR (Dinâmica Transitória 1D)
    # ----------------------------------------------------
    xt = torch.cat([x, t], dim=1)
    T_c = modelo_cond(xt)
    
    dTc_dt = torch.autograd.grad(T_c, t, grad_outputs=torch.ones_like(T_c), create_graph=True)[0]
    dTc_dx = torch.autograd.grad(T_c, x, grad_outputs=torch.ones_like(T_c), create_graph=True)[0]
    
    res_cond = dTc_dt + V_C * dTc_dx - ALPHA_C * (T_SAT_VAPOR - T_c)
    loss_cond_pde = torch.mean(res_cond**2)

    # ----------------------------------------------------
    # 2. EDOs MECANÍSTICAS DAS TORRES (Restrepo-Reyes, Jayaweera)
    # ----------------------------------------------------
    zt = torch.cat([z, t], dim=1)
    out_torres = modelo_torres(zt)
    loss_torres_ode = 0
    
    for i in range(3):
        # Desempacota variáveis para a torre i
        T_L = out_torres[:, i*4 + 0: i*4 + 1]  # Temperatura Água
        T_G = out_torres[:, i*4 + 1: i*4 + 2]  # Temperatura Ar
        Y_w = out_torres[:, i*4 + 2: i*4 + 3]  # Razão Umidade Ar
        L_w = out_torres[:, i*4 + 3: i*4 + 4]  # Vazão mássica de Água
        
        # Derivadas espaciais na vertical d(*)/dz
        dT_L_dz = torch.autograd.grad(T_L, z, grad_outputs=torch.ones_like(T_L), create_graph=True)[0]
        dT_G_dz = torch.autograd.grad(T_G, z, grad_outputs=torch.ones_like(T_G), create_graph=True)[0]
        dY_w_dz = torch.autograd.grad(Y_w, z, grad_outputs=torch.ones_like(Y_w), create_graph=True)[0]
        dL_w_dz = torch.autograd.grad(L_w, z, grad_outputs=torch.ones_like(L_w), create_graph=True)[0]
        
        # Parâmetros operacionais da torre atual
        ky_am = TORRES_PARAMS[i]['k_y_am']
        hg_ah = TORRES_PARAMS[i]['h_g_ah']
        gb    = TORRES_PARAMS[i]['G_B']
        
        Y_s = Y_sat(T_L) # Saturação na interface água-ar
        
        # EDO 1: Mudança de Umidade do Ar
        res_Yw = dY_w_dz - (ky_am / gb) * (Y_s - Y_w)
        
        # EDO 2: Evaporação (redução do fluxo de água)
        res_Lw = dL_w_dz - ky_am * (Y_s - Y_w)
        
        # EDO 3: Temperatura do Gás/Ar
        numerador_TG = hg_ah*(T_L - T_G) + ky_am*(Y_s - Y_w)*C_PV*(T_L - T_G)
        denominador_TG = gb * (C_PA + Y_w * C_PV)
        res_TG = dT_G_dz - (numerador_TG / denominador_TG)
        
        # EDO 4: Temperatura do Líquido (Balanço Entálpico)
        H_g = H_G_entalpia(T_G, Y_w)
        dH_g_dz = torch.autograd.grad(H_g, z, grad_outputs=torch.ones_like(H_g), create_graph=True)[0]
        
        res_TL = dT_L_dz - (gb * dH_g_dz - C_PW * T_L * dL_w_dz) / (L_w * C_PW + 1e-4)
        
        # Acumular resíduos
        loss_torres_ode += torch.mean(res_Yw**2 + res_Lw**2 + res_TG**2 + res_TL**2)

    # ----------------------------------------------------
    # 3. BOUNDARY CONDITIONS E ACOPLAMENTO (BVP)
    # ----------------------------------------------------
    # Condições de fundo da torre (z = 0), ar entra
    z_0 = torch.zeros_like(t); zt_0 = torch.cat([z_0, t], dim=1)
    out_0 = modelo_torres(zt_0)
    
    # Condições de topo da torre (z = Z_T), água entra
    z_top = torch.ones_like(t) * Z_T; zt_top = torch.cat([z_top, t], dim=1)
    out_top = modelo_torres(zt_top)
    
    # Condensador fim (x = L_c), água vai para a torre
    x_Lc = torch.ones_like(t) * L_c; xt_Lc = torch.cat([x_Lc, t], dim=1)
    Tc_out = modelo_cond(xt_Lc)
    
    # Condensador início (x = 0), água retorna da bacia das torres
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
        
        # Topo: Água vem do condensador
        loss_bc += torch.mean((T_L_top - Tc_out)**2)
        loss_bc += torch.mean((L_w_top - TORRES_PARAMS[i]['L_in'])**2)
        
        # Fundo: Ar ambiente entra
        loss_bc += torch.mean((T_G_0 - T_G_AMB)**2)
        loss_bc += torch.mean((Y_w_0 - Y_W_AMB)**2)
        
        # Cálculo da mistura de retorno
        soma_L_0 += L_w_0
        soma_L_T += L_w_0 * T_L_0

    # Retorno termodinâmico ao condensador
    T_mistura = soma_L_T / (soma_L_0 + 1e-4)
    loss_acoplamento = torch.mean((Tc_in - T_mistura)**2)

    # Função de perda total com ponderações estáticas (pode evoluir para Adaptive Weighting)
    loss_total = loss_cond_pde + loss_torres_ode + 10 * loss_bc + 10 * loss_acoplamento
    
    return loss_total, loss_cond_pde.item(), loss_torres_ode.item()