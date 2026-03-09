import os
import sys
import torch
import deepxde as dde
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt

# Configuração do backend
os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==========================================
# 1. CARREGAMENTO DO MODELO
# ==========================================
def output_transform(x, y):
    """A mesma transformação usada no treino para a Torre Única (5 variáveis)"""
    bias = torch.tensor([
        0.4,                 # Condensador
        0.4, 0.0, 0.0, 0.5   # Torre Única
    ], dtype=y.dtype, device=y.device)
    return torch.nn.functional.softplus(y) + bias

print("A carregar o motor de Inteligência Artificial...")
# Recria a arquitetura da rede (idêntica ao main.py)
net = dde.nn.FNN([2] + [64]*4 + [5], "tanh", "Glorot normal")
net.apply_output_transform(output_transform)

# Tenta carregar os pesos salvos
try:
    net.load_state_dict(torch.load("modelo_deepxde.pth", weights_only=True))
    net.eval()
    print("Modelo carregado com sucesso! Iniciando interface...")
except FileNotFoundError:
    print("ERRO: O ficheiro 'modelo_deepxde.pth' não foi encontrado.")
    print("Por favor, rode o 'main.py' primeiro para treinar a rede.")
    sys.exit()

# ==========================================
# 2. FUNÇÃO DE PREDIÇÃO PARA A INTERFACE
# ==========================================
def prever_sistema(z_input, t_input):
    """Recebe o Z e o t do utilizador e retorna as temperaturas e o gráfico."""
    
    # --- PARTE A: Predição no Ponto Específico ---
    X_ponto = torch.tensor([[z_input, t_input]], dtype=torch.float32)
    
    with torch.no_grad():
        y_ponto = net(X_ponto).numpy()[0]
    
    # Extrai os valores escalonados e multiplica por 10 (se usou a escala do exemplo)
    # Ajuste o fator multiplicador conforme a escala real que você definiu no projeto
    T_condensador = y_ponto[0] * 10
    T_agua_torre  = y_ponto[1] * 10
    T_ar_torre    = y_ponto[2] * 10
    
    texto_resultado = (
        f"**Resultados Exatos em Z = {z_input:.2f} e t = {t_input:.2f}s:**\n\n"
        f"🔹 **Temperatura da Água (Torre):** {T_agua_torre:.2f} °C\n"
        f"🔸 **Temperatura do Ar (Torre):** {T_ar_torre:.2f} °C\n"
        f"⚙️ **Temperatura no Condensador:** {T_condensador:.2f} °C"
    )

    # --- PARTE B: Gerar Gráfico de toda a Torre naquele instante t ---
    z_plot = np.linspace(0, 1, 100)
    t_plot = np.ones(100) * t_input
    X_grafico = np.vstack((z_plot, t_plot)).T
    X_tensor = torch.tensor(X_grafico, dtype=torch.float32)
    
    with torch.no_grad():
        y_grafico = net(X_tensor).numpy()
        
    TL_plot = y_grafico[:, 1] * 10
    TG_plot = y_grafico[:, 2] * 10
    Tc_plot = y_grafico[:, 0] * 10

    plt.figure(figsize=(8, 5))
    plt.plot(z_plot, TL_plot, 'b-', label='Temp. Água (Torre)', linewidth=2.5)
    plt.plot(z_plot, TG_plot, 'r--', label='Temp. Ar (Torre)', linewidth=2.5)
    plt.axhline(y=Tc_plot[0], color='g', linestyle=':', label='Temp. Condensador', linewidth=2)
    
    # Marca o ponto exato que o utilizador escolheu com um 'X' negro
    plt.plot(z_input, T_agua_torre, 'kx', markersize=10, markeredgewidth=2, label='Seu Ponto')
    
    plt.title(f"Perfil Térmico da Torre no Instante t = {t_input:.2f}s", fontsize=14)
    plt.xlabel("Altura da Torre (Z) [0=Fundo, 1=Topo]", fontsize=12)
    plt.ylabel("Temperatura (°C)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    # Salva temporariamente para a interface ler
    caminho_grafico = "temp_plot.png"
    plt.savefig(caminho_grafico)
    plt.close()

    return texto_resultado, caminho_grafico

# ==========================================
# 3. CONSTRUÇÃO DA INTERFACE WEB (GRADIO)
# ==========================================
with gr.Blocks(theme=gr.themes.Soft()) as interface:
    gr.Markdown("# 🏭 Painel do Gêmeo Digital: Sistema de Arrefecimento")
    gr.Markdown("Insira as coordenadas espaciais e temporais para obter a inferência imediata da Rede Neural Informada pela Física (PINN).")
    
    with gr.Row():
        with gr.Column():
            z_slider = gr.Slider(minimum=0.0, maximum=1.0, step=0.01, value=0.5, label="Altura na Torre (Z) [0=Base, 1=Topo]")
            t_slider = gr.Slider(minimum=0.0, maximum=2.0, step=0.1, value=1.5, label="Instante de Tempo (t)")
            btn_prever = gr.Button("Executar Inferência", variant="primary")
            
            resultado_texto = gr.Markdown("Aguardando parâmetros...")
            
        with gr.Column():
            resultado_grafico = gr.Image(type="filepath", label="Perfil Termodinâmico em Tempo Real")
            
    # Conecta o botão à função Python
    btn_prever.click(
        fn=prever_sistema,
        inputs=[z_slider, t_slider],
        outputs=[resultado_texto, resultado_grafico]
    )

if __name__ == "__main__":
    print("A iniciar o servidor web local...")
    # Lança a interface no navegador
    interface.launch(inbrowser=True)