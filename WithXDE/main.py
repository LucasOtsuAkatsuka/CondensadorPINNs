import os
import sys
import numpy as np

os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
from src import config as cfg
from src.physics import pde_system
from src.boundaries import boundary_bottom, boundary_top

def get_constant(val):
    return lambda X: np.full((len(X), 1), val)

def output_transform(x, y):
    """
    O SEGREDO: O Softplus atua como uma barreira que obriga a rede a manter
    absolutamente TODAS as previsões estritamente positivas (>0).
    Isto impede que a rede entre em colapso termodinâmico.
    """
    # Novo bias físico para impedir o "mínimo local reverso". Garante que a Água (TL) 
    # e o Condensador (Tc) sempre iniciem mais quentes que o Ar (TG).
    bias = torch.tensor([
        0.4,                 # 0: Tc
        0.4, 0.0, 0.0, 0.5,  # 1-4: Torre 1 (TL, TG, Yw, Lw)
        0.4, 0.0, 0.0, 0.5,  # 5-8: Torre 2
        0.4, 0.0, 0.0, 0.5   # 9-12: Torre 3
    ], dtype=y.dtype, device=y.device)
    
    return torch.nn.functional.softplus(y) + bias

def main():
    print("A configurar o ambiente DeepXDE...")
    
    geom = dde.geometry.Interval(0, cfg.Z_T)
    timedomain = dde.geometry.TimeDomain(0, cfg.T_MAX)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    condicoes = []
    
    bc_cond_in = dde.icbc.OperatorBC(
        geomtime, 
        lambda X, y, _: y[:, 0:1] - ((y[:, 4:5]*y[:, 1:2] + y[:, 8:9]*y[:, 5:6] + y[:, 12:13]*y[:, 9:10]) / (y[:, 4:5]+y[:, 8:9]+y[:, 12:13]+1e-4)),
        boundary_bottom
    )
    condicoes.append(bc_cond_in)

    for i in range(3):
        idx = 1 + (i * 4)
        bc_TL_top = dde.icbc.OperatorBC(geomtime, lambda X, y, _, i=idx: y[:, i:i+1] - y[:, 0:1], boundary_top)
        bc_Lw_top = dde.icbc.DirichletBC(geomtime, get_constant(cfg.TORRES_PARAMS[i]['L_in']), boundary_top, component=idx+3)
        bc_TG_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.T_G_AMB), boundary_bottom, component=idx+1)
        bc_Yw_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.Y_W_AMB), boundary_bottom, component=idx+2)
        condicoes.extend([bc_TL_top, bc_Lw_top, bc_TG_bot, bc_Yw_bot])

    data = dde.data.TimePDE(geomtime, pde_system, condicoes, num_domain=1500, num_boundary=300)

    net = dde.nn.FNN([2] + [64]*4 + [13], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform) # Aplica o Filtro de Positividade e Bias
    model = dde.Model(data, net)
    
    # Pesos GIGANTES para as fronteiras, obrigando a rede a não as ignorar
    pesos = [1.0] * 13 + [100.0] * 13
    
    print("\n[Fase 1] Exploração Termodinâmica (Adam)...")
    model.compile("adam", lr=1e-3, loss_weights=pesos)
    model.train(iterations=5000, display_every=1000)
    
    print("\n[Fase 2] Polimento Fino da Física Exata (L-BFGS)...")
    model.compile("L-BFGS", loss_weights=pesos)
    model.train() 
    
    torch.save(net.state_dict(), "modelo_deepxde.pth")
    print("\nTreino finalizado! O 'cérebro' foi guardado em 'modelo_deepxde.pth'.")

if __name__ == "__main__":
    main()