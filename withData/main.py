import os
import sys
import numpy as np
import pandas as pd

os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
from src import config as cfg
from src.physics import pde_system, ky_am_var
from src.boundaries import boundary_bottom, boundary_top

def get_constant(val):
    return lambda X: np.full((len(X), 1), val)

def output_transform(x, y):
    bias = torch.tensor([
        0.4, 0.4, 0.0, 0.0, 0.5
    ], dtype=y.dtype, device=y.device)
    return torch.nn.functional.softplus(y) + bias

def main():
    if not os.path.exists("dados_sensores.csv"):
        print("ERRO: Ficheiro 'dados_sensores.csv' não encontrado!")
        return
        
    print("A carregar telemetria da máquina...")
    df = pd.read_csv("dados_sensores.csv")
    X_dados = df[['Z', 't']].values
    y_TL_sensor = df['T_L'].values.reshape(-1, 1)
    y_TG_sensor = df['T_G'].values.reshape(-1, 1)

    print("A configurar o ambiente DeepXDE...")
    geom = dde.geometry.Interval(0, cfg.Z_T)
    timedomain = dde.geometry.TimeDomain(0, cfg.T_MAX)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    # 1. CONDIÇÕES DE CONTORNO FÍSICAS (Bordas)
    condicoes = []
    bc_cond_in = dde.icbc.OperatorBC(geomtime, lambda X, y, _: y[:, 0:1] - y[:, 1:2], boundary_bottom)
    bc_TL_top = dde.icbc.OperatorBC(geomtime, lambda X, y, _: y[:, 1:2] - y[:, 0:1], boundary_top)
    bc_Lw_top = dde.icbc.DirichletBC(geomtime, get_constant(cfg.TORRE_PARAMS['L_in']), boundary_top, component=4)
    bc_TG_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.T_G_AMB), boundary_bottom, component=2)
    bc_Yw_bot = dde.icbc.DirichletBC(geomtime, get_constant(cfg.Y_W_AMB), boundary_bottom, component=3)
    
    condicoes.extend([bc_cond_in, bc_TL_top, bc_Lw_top, bc_TG_bot, bc_Yw_bot])

    # 2. CONDIÇÕES INICIAIS (A PEÇA QUE FALTAVA PARA PARAR A ONDULAÇÃO)
    # Dizemos à rede como a máquina se encontrava exatamente no instante t=0
    # Isto impede o otimizador de inventar "barrigas" soltas no tempo.
    ic_cond = dde.icbc.IC(geomtime, lambda X: 3.0 + 1.0 * X[:, 0:1], lambda _, on_initial: on_initial, component=0)
    ic_TL = dde.icbc.IC(geomtime, lambda X: 3.0 + 1.0 * X[:, 0:1], lambda _, on_initial: on_initial, component=1)
    ic_TG = dde.icbc.IC(geomtime, lambda X: 2.0 + 1.2 * X[:, 0:1], lambda _, on_initial: on_initial, component=2)
    
    condicoes.extend([ic_cond, ic_TL, ic_TG])

    # 3. ANCORAGEM AOS SENSORES (O SEGREDO DA PINN INVERSA)
    ancora_agua = dde.icbc.PointSetBC(X_dados, y_TL_sensor, component=1)
    ancora_ar = dde.icbc.PointSetBC(X_dados, y_TG_sensor, component=2)
    condicoes.extend([ancora_agua, ancora_ar])

    # 4. COMPILAÇÃO DO MODELO
    # Adicionamos num_initial=200 para o computador gerar 200 pontos de teste no tempo t=0
    data = dde.data.TimePDE(geomtime, pde_system, condicoes, num_domain=1000, num_boundary=200, num_initial=200)

    net = dde.nn.FNN([2] + [64]*4 + [5], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    model = dde.Model(data, net)
    
    # ATENÇÃO AOS PESOS: Temos de declarar exatamente 15 pesos agora.
    # 5 EDOs + 5 Contornos (Bordas) + 3 Condições Iniciais + 2 Pontos de Dados
    # Damos muito peso (500) às fronteiras para forçar a linha a conectar perfeitamente
    pesos = [1.0]*5 + [500.0]*5 + [100.0]*3 + [50.0]*2
    
    var_callback = dde.callbacks.VariableValue([ky_am_var], period=500, filename="desgaste.txt")
    
    print(f"\n[Fase 1] Diagnóstico Inicial. Chute inicial do desgaste: {ky_am_var.item():.4f}")
    model.compile("adam", lr=1e-3, loss_weights=pesos, external_trainable_variables=[ky_am_var])
    model.train(iterations=5000, callbacks=[var_callback], display_every=1000)
    
    print("\n[Fase 2] Polimento Fino da Descoberta (L-BFGS)...")
    model.compile("L-BFGS", loss_weights=pesos, external_trainable_variables=[ky_am_var])
    model.train(callbacks=[var_callback])
    
    print("\n=======================================================")
    print(f"DIAGNÓSTICO CONCLUÍDO! Valor Real Descoberto: {ky_am_var.item():.4f}")
    print("=======================================================\n")
    
    torch.save(net.state_dict(), "modelo_inverso.pth")
    print("O Gêmeo Digital Calibrado foi guardado em 'modelo_inverso.pth'.")

if __name__ == "__main__":
    main()