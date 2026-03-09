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
    bias = torch.tensor([
        0.4,                 # 0: Tc (Condensador)
        0.4, 0.0, 0.0, 0.5   # 1-4: Torre Única (TL, TG, Yw, Lw)
    ], dtype=y.dtype, device=y.device)
    
    return torch.nn.functional.softplus(y) + bias

def main():
    print("A configurar o ambiente DeepXDE...")
    
    geom = dde.geometry.Interval(0, cfg.Z_T)
    timedomain = dde.geometry.TimeDomain(0, cfg.T_MAX)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    condicoes = []
    
    # A mistura térmica desaparece. A água entra no condensador com a 
    # exata mesma temperatura que saiu do fundo da torre (Tc = TL).
    bc_cond_in = dde.icbc.OperatorBC(
        geomtime,
        lambda X, y, _: y[:, 0:1] - y[:, 1:2],
        boundary_bottom
    )
    condicoes.append(bc_cond_in)

    # Condições da Torre Única
    bc_TL_top = dde.icbc.OperatorBC(geomtime, lambda X, y, _: y[:, 1:2] - y[:, 0:1], boundary_top)
    bc_Lw_top = dde.icbc.DirichletBC(geomtime, get_constant(cfg.TORRE_PARAMS['L_in']), boundary_top, component=4)
    bc_TG_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.T_G_AMB), boundary_bottom, component=2)
    bc_Yw_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.Y_W_AMB), boundary_bottom, component=3)
    
    condicoes.extend([bc_TL_top, bc_Lw_top, bc_TG_bot, bc_Yw_bot])

    data = dde.data.TimePDE(geomtime, pde_system, condicoes, num_domain=1500, num_boundary=300)

    # Arquitetura simplificada de 13 para 5 saídas finais
    net = dde.nn.FNN([2] + [64]*4 + [5], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    model = dde.Model(data, net)
    
    # Pesos: 5 Equações Diferenciais + 5 Condições de Contorno = 10 pesos
    pesos = [1.0] * 5 + [100.0] * 5
    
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