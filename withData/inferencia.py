import os
import sys

os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
import numpy as np
import matplotlib.pyplot as plt

def output_transform(x, y):
    bias = torch.tensor([0.4, 0.4, 0.0, 0.0, 0.5], dtype=y.dtype, device=y.device)
    return torch.nn.functional.softplus(y) + bias

def main():
    print("A carregar o Gêmeo Digital Calibrado...")
    net = dde.nn.FNN([2] + [64]*4 + [5], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    
    try:
        net.load_state_dict(torch.load("modelo_inverso.pth", weights_only=True))
        net.eval()
    except FileNotFoundError:
        print("Ficheiro 'modelo_inverso.pth' não encontrado. Execute o 'main.py' primeiro!")
        return

    # Inferência preditiva no tempo t = 1.5
    z_plot = np.linspace(0, 1, 100)
    t_plot = np.ones(100) * 1.5
    X_tensor = torch.tensor(np.vstack((z_plot, t_plot)).T, dtype=torch.float32)
    
    with torch.no_grad():
        previsao = net(X_tensor).numpy()
    
    Tc = previsao[:, 0] * 10
    TL = previsao[:, 1] * 10
    TG = previsao[:, 2] * 10

    plt.figure(figsize=(10, 6))
    plt.plot(z_plot, TL, 'b-', label='Temperatura da Água', linewidth=3)
    plt.plot(z_plot, TG, 'r--', label='Temperatura do Ar', linewidth=3)
    plt.plot(z_plot, Tc, 'g:', label='Temp. do Condensador', linewidth=2)
    
    plt.title('Perfil Térmico Preditivo da Máquina Desgastada', fontsize=14, fontweight='bold')
    plt.xlabel('Altura Z', fontsize=12)
    plt.ylabel('Temperatura (°C)', fontsize=12)
    plt.grid(True, linestyle='--')
    plt.legend()
    plt.tight_layout()
    plt.savefig("Grafico_Inferencia.png", dpi=300)
    print("Gráfico 'Grafico_Inferencia.png' gerado com sucesso!")
    plt.show()

if __name__ == "__main__":
    main()