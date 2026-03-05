import os
import sys

# Informa ao DeepXDE que o motor matemático será o PyTorch ANTES de o importar
os.environ["DDE_BACKEND"] = "pytorch"
# Garante que a pasta src será encontrada
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
from src import config as cfg
from src.physics import pde_system
from src.boundaries import boundary_bottom, boundary_top

def main():
    print("A configurar o ambiente DeepXDE...")
    
    # 1. Domínio Físico
    geom = dde.geometry.Interval(0, cfg.Z_T)
    timedomain = dde.geometry.TimeDomain(0, cfg.T_MAX)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    # 2. Configuração de Acoplamento (BVP - Boundary Value Problem)
    condicoes = []
    
    # Mix térmico de retorno das 3 torres para a entrada do condensador
    bc_cond_in = dde.icbc.OperatorBC(
        geomtime, 
        lambda X, y, _: y[:, 0:1] - ((y[:, 4:5]*y[:, 1:2] + y[:, 8:9]*y[:, 5:6] + y[:, 12:13]*y[:, 9:10]) / (y[:, 4:5]+y[:, 8:9]+y[:, 12:13]+1e-4)),
        boundary_bottom
    )
    condicoes.append(bc_cond_in)

    # Condições individuais para as 3 torres
    for i in range(3):
        idx = 1 + (i * 4)
        # Topo: Água sai do condensador e entra nas torres
        bc_TL_top = dde.icbc.OperatorBC(geomtime, lambda X, y, _, i=idx: y[:, i:i+1] - y[:, 0:1], boundary_top)
        bc_Lw_top = dde.icbc.OperatorBC(geomtime, lambda X, y, _, i=idx, L=cfg.TORRES_PARAMS[i]['L_in']: y[:, i+3:i+4] - L, boundary_top)
        
        # Fundo: Ar fresco entra nas torres
        bc_TG_bot = dde.icbc.OperatorBC(geomtime, lambda X, y, _, i=idx: y[:, i+1:i+2] - cfg.T_G_AMB, boundary_bottom)
        bc_Yw_bot = dde.icbc.OperatorBC(geomtime, lambda X, y, _, i=idx: y[:, i+2:i+3] - cfg.Y_W_AMB, boundary_bottom)
        
        condicoes.extend([bc_TL_top, bc_Lw_top, bc_TG_bot, bc_Yw_bot])

    # 3. Compilar a Data no DeepXDE (1500 pontos aleatórios espalhados)
    data = dde.data.TimePDE(geomtime, pde_system, condicoes, num_domain=1500, num_boundary=300)

    # 4. Arquitetura da Rede Neural (2 entradas [espaço, tempo], 4 camadas de 64 neurônios, 13 saídas)
    net = dde.nn.FNN([2] + [64]*4 + [13], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    
    # 5. Iniciar o Ciclo de Treino
    print("\nIniciando o treino modularizado com DeepXDE...")
    model.train(iterations=5000, display_every=500)
    
    # 6. Guardar APENAS OS PESOS da rede (Padrão PyTorch puro, super eficiente)
    torch.save(net.state_dict(), "modelo_deepxde.pth")
    print("\nTreino finalizado! O 'cérebro' foi guardado em 'modelo_deepxde.pth'.")

if __name__ == "__main__":
    main()