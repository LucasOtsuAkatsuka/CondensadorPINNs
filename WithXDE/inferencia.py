import os
import sys

os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
import numpy as np
import matplotlib.pyplot as plt

def output_transform(x, y):
    bias = torch.tensor([
        0.4, 
        0.4, 0.0, 0.0, 0.5,
        0.4, 0.0, 0.0, 0.5,
        0.4, 0.0, 0.0, 0.5
    ], dtype=y.dtype, device=y.device)
    return torch.nn.functional.softplus(y) + bias

def main():
    print("A carregar o Gêmeo Digital treinado...")
    
    net = dde.nn.FNN([2] + [64]*4 + [13], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    
    try:
        net.load_state_dict(torch.load("modelo_deepxde.pth", weights_only=True))
        net.eval() 
        print("Modelo de pesos carregado com sucesso!\n")
    except FileNotFoundError:
        print("Arquivo de pesos não encontrado, execute 'python main.py'")
        return

    # Prever 100 pontos no tempo 1.5 em toda a altura da torre
    z_plot = np.linspace(0, 1, 100)
    t_plot = np.ones(100) * 1.5
    X_entrada = np.vstack((z_plot, t_plot)).T
    X_tensor = torch.tensor(X_entrada, dtype=torch.float32)
    
    with torch.no_grad():
        previsao = net(X_tensor).numpy()
    
    T_c = previsao[:, 0]
    T_L1 = previsao[:, 1]
    T_G1 = previsao[:, 2]

    # Plota os gráficos com design profissional
    plt.figure(figsize=(11, 6))
    
    plt.plot(z_plot, T_L1, label='Temperatura da Água', color='blue', linewidth=3)
    plt.plot(z_plot, T_G1, label='Temperatura do Ar', color='red', linestyle='--', linewidth=3)
    plt.plot(z_plot, T_c, label='Temp. do Condensador', color='green', linestyle=':', linewidth=2)
    

    plt.title('Perfil Termodinâmico', fontsize=15, fontweight='bold')
    plt.xlabel('Altura da Torre de Arrefecimento Z', fontsize=13)
    plt.ylabel('Temperatura', fontsize=13)
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    
    plt.savefig("Grafico_Inferencia.png", dpi=300)
    print("Gráfico gerado")
    plt.show()

if __name__ == "__main__":
    main()