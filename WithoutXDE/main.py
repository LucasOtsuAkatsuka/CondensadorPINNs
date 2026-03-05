import os
import sys

# Garante que a pasta raiz do projeto está no caminho do Python
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from src import config as cfg
from src.models import MLP
from src.loss import compute_loss

# =========================================================================
# Inicialização e Loop de Treinamento
# =========================================================================

def main():
    torch.manual_seed(42)
    print(f"A iniciar simulação. Dispositivo utilizado: {cfg.DEVICE}")

    # Instanciar Redes Neurais
    modelo_cond = MLP(input_dim=2, output_dim=1).to(cfg.DEVICE)
    modelo_torres = MLP(input_dim=2, output_dim=12).to(cfg.DEVICE)

    # Configurar Otimizador
    optimizer = torch.optim.Adam(
        list(modelo_cond.parameters()) + list(modelo_torres.parameters()), 
        lr=1e-3
    )

    epocas = 5000
    print("A iniciar o treino das Redes Híbridas (Artigo Jayaweera et al.)...")

    # Loop de Treinamento
    for epoch in range(epocas):
        optimizer.zero_grad()
        
        loss, l_pde, l_ode = compute_loss(modelo_cond, modelo_torres)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            print(f"Época {epoch:4d} | Total: {loss.item():.4e} | PDE Cond: {l_pde:.4e} | EDO Torres: {l_ode:.4e}")

    print("Treino finalizado com sucesso.")
    
    # =========================================================================
    # SALVAR OS MODELOS TREINADOS
    # =========================================================================
    print("A guardar os pesos da rede neural (modelos treinados)...")
    torch.save(modelo_cond.state_dict(), "pinn_condensador.pth")
    torch.save(modelo_torres.state_dict(), "pinn_torres.pth")
    print("Ficheiros 'pinn_condensador.pth' e 'pinn_torres.pth' criados na raiz do projeto!")

if __name__ == "__main__":
    main()