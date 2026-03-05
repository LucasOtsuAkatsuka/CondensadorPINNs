import os
import sys

# Motor do DeepXDE
os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepxde as dde
import torch
import numpy as np
import matplotlib.pyplot as plt

def main():
    print("A carregar o Surrogato Digital (Gêmeo Digital) treinado...")
    
    # 1. Recriamos a mesmíssima estrutura da rede neural (FNN)
    net = dde.nn.FNN([2] + [64]*4 + [13], "tanh", "Glorot normal")
    
    # 2. Carregamos a inteligência gravada no ficheiro .pth
    try:
        net.load_state_dict(torch.load("modelo_deepxde.pth", weights_only=True))
        net.eval() # Modo de previsão
        print("Modelo 'modelo_deepxde.pth' carregado com sucesso!\n")
    except FileNotFoundError:
        print("Ficheiro 'modelo_deepxde.pth' não encontrado. Corra 'python main.py' primeiro!")
        return

    # 3. Vamos simular um instante de tempo e espaço exato!
    # Quero prever toda a altura da torre (z de 0 a 1) num tempo fixo (ex: t = 1.5)
    z_plot = np.linspace(0, 1, 100)
    t_plot = np.ones(100) * 1.5
    X_entrada = np.vstack((z_plot, t_plot)).T
    
    # Como o DeepXDE roda sobre PyTorch, passamos a entrada como Tensor
    X_tensor = torch.tensor(X_entrada, dtype=torch.float32)
    
    # 4. A magia (Inferência num milissegundo)
    with torch.no_grad():
        previsao = net(X_tensor).numpy()
    
    # Extrair os perfis da Torre 1 (Índices: Tc=0, TL1=1, TG1=2)
    T_c = previsao[:, 0]
    T_L1 = previsao[:, 1]
    T_G1 = previsao[:, 2]

    # 5. Plotar os Gráficos Científicos
    plt.figure(figsize=(10, 6))
    
    plt.plot(z_plot, T_L1, label='Temp. da Água (Líquido)', color='blue', linewidth=2.5)
    plt.plot(z_plot, T_G1, label='Temp. do Ar (Gás)', color='red', linestyle='--', linewidth=2.5)
    plt.plot(z_plot, T_c, label='Temp. do Condensador', color='green', linestyle=':', linewidth=2)
    
    plt.title('Previsão Instantânea: Torre de Arrefecimento (Modelo Modular DeepXDE)', fontsize=14)
    plt.xlabel('Coordenada Espacial Z (0 = Bacia, 1 = Topo)', fontsize=12)
    plt.ylabel('Temperatura', fontsize=12)
    
    # Anotações físicas
    plt.annotate('Água cai e arrefece', xy=(0.5, T_L1[50]), xytext=(0.55, T_L1[50]+0.1),
                 arrowprops=dict(facecolor='blue', shrink=0.05))
    plt.annotate('Ar sobe e aquece', xy=(0.5, T_G1[50]), xytext=(0.25, T_G1[50]-0.1),
                 arrowprops=dict(facecolor='red', shrink=0.05))
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig("Grafico_Inferencia.png", dpi=300)
    print("Gráfico final gerado! Verifique a imagem 'Grafico_Inferencia.png'.")
    plt.show()

if __name__ == "__main__":
    main()