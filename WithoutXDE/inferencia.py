import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt

# Garante que a pasta raiz do projeto está no caminho do Python
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as cfg
from src.models import MLP

def main():
    print("A carregar os modelos treinados...")
    
    # 1. Recriar a estrutura vazia das Redes
    modelo_torres = MLP(input_dim=2, output_dim=12).to(cfg.DEVICE)
    
    # 2. Carregar o "cérebro" treinado que guardámos no main.py
    try:
        modelo_torres.load_state_dict(torch.load("pinn_torres.pth"))
        modelo_torres.eval() # Coloca a rede em modo de previsão (desliga o treino)
        print("Modelos carregados com sucesso!")
    except FileNotFoundError:
        print("Erro: Ficheiro 'pinn_torres.pth' não encontrado. Corra o main.py primeiro!")
        return

    # 3. Fazer uma previsão (Inferência)!
    # Vamos simular o que acontece ao longo da altura da Torre 1 no instante de tempo t = 1.0
    
    Z_resolucao = 100 # Vamos criar 100 pontos ao longo da altura da torre
    
    # Criar um tensor com alturas variando de 0 (Fundo) a 1 (Topo)
    z_vetor = torch.linspace(0, cfg.Z_T, Z_resolucao).view(-1, 1).to(cfg.DEVICE)
    
    # Criar um tensor com o tempo fixo (t = 1.0)
    t_vetor = torch.ones_like(z_vetor) * 1.0
    
    # Juntar os dois: Entrada para a rede [z, t]
    entrada_rede = torch.cat([z_vetor, t_vetor], dim=1)
    
    # Pedir à rede para prever a física! (Instantâneo)
    with torch.no_grad(): # Não precisamos calcular gradientes para usar o modelo
        previsao = modelo_torres(entrada_rede)
    
    # 4. Extrair os dados previstos (Torre 1 usa os índices 0 a 3)
    z_plot = z_vetor.cpu().numpy()
    T_L = previsao[:, 0].cpu().numpy() # Temperatura da Água
    T_G = previsao[:, 1].cpu().numpy() # Temperatura do Ar

    # 5. Criar um gráfico visual do resultado
    plt.figure(figsize=(10, 6))
    
    plt.plot(z_plot, T_L, label='Temp. da Água (Líquido)', color='blue', linewidth=2)
    plt.plot(z_plot, T_G, label='Temp. do Ar (Gás)', color='red', linestyle='--', linewidth=2)
    
    plt.title('Perfil de Temperaturas ao Longo da Torre de Arrefecimento', fontsize=14)
    plt.xlabel('Altura da Torre (Z) - 0 é a bacia, 1 é o topo', fontsize=12)
    plt.ylabel('Temperatura (Normalizada)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12)
    
    # Destacar os processos físicos
    plt.annotate('Água entra quente', xy=(1, T_L[-1]), xytext=(0.8, T_L[-1]+0.1),
                 arrowprops=dict(facecolor='blue', shrink=0.05))
    plt.annotate('Ar entra frio', xy=(0, T_G[0]), xytext=(0.1, T_G[0]-0.1),
                 arrowprops=dict(facecolor='red', shrink=0.05))
                 
    plt.tight_layout()
    plt.savefig('Perfil_Termico_Torre.png')
    print("Gráfico gerado e guardado como 'Perfil_Termico_Torre.png'.")
    plt.show()

if __name__ == "__main__":
    main()