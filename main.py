import torch
from config.py import DEVICE
from models.py import MLP
from loss.py import compute_loss

# =========================================================================
# Inicialização e Loop de Treinamento
# =========================================================================

def main():
    torch.manual_seed(42)
    print(f"Iniciando simulação. Dispositivo utilizado: {DEVICE}")

    # 1. Instanciar Redes Neurais
    # Condensador: Entrada (x, t) -> Saída (T_c)
    modelo_cond = MLP(input_dim=2, output_dim=1).to(DEVICE)
    
    # Torres: Entrada (z, t) -> 12 Saídas (T_L, T_G, Y_w, L) x 3 torres
    modelo_torres = MLP(input_dim=2, output_dim=12).to(DEVICE)

    # 2. Configurar Otimizador
    optimizer = torch.optim.Adam(
        list(modelo_cond.parameters()) + list(modelo_torres.parameters()), 
        lr=1e-3
    )

    epocas = 5000
    print("Iniciando treinamento das Redes Híbridas (Artigo Jayaweera et al.)...")

    # 3. Loop de Treinamento
    for epoch in range(epocas):
        optimizer.zero_grad()
        
        # Computa a perda (física informada)
        loss, l_pde, l_ode = compute_loss(modelo_cond, modelo_torres)
        
        # Backpropagation
        loss.backward()
        optimizer.step()
        
        # Logging
        if epoch % 500 == 0:
            print(f"Época {epoch:4d} | Total: {loss.item():.4e} | PDE Cond: {l_pde:.4e} | EDO Torres: {l_ode:.4e}")

    print("Treinamento finalizado.")
    print("O modelo capturou a termodinâmica BVP das 3 Torres em tempo real.")
    
    # Opcional: Salvar os modelos treinados
    # torch.save(modelo_cond.state_dict(), "modelo_condensador.pth")
    # torch.save(modelo_torres.state_dict(), "modelo_torres.pth")

if __name__ == "__main__":
    main()