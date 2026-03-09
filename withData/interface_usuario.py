import os
import sys
import torch
import deepxde as dde
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt

os.environ["DDE_BACKEND"] = "pytorch"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def output_transform(x, y):
    bias = torch.tensor([0.4, 0.4, 0.0, 0.0, 0.5], dtype=y.dtype, device=y.device)
    return torch.nn.functional.softplus(y) + bias

print("A carregar motor gráfico...")
net = dde.nn.FNN([2] + [64]*4 + [5], "tanh", "Glorot normal")
net.apply_output_transform(output_transform)

try:
    net.load_state_dict(torch.load("modelo_inverso.pth", weights_only=True))
    net.eval()
except Exception as e:
    print("Aviso: 'modelo_inverso.pth' não encontrado. A interface não funcionará corretamente.")

def prever_temperatura(z_val, t_val):
    X_ponto = torch.tensor([[z_val, t_val]], dtype=torch.float32)
    with torch.no_grad():
        y_ponto = net(X_ponto).numpy()[0]
    
    t_agua = y_ponto[1] * 10
    t_ar = y_ponto[2] * 10
    t_cond = y_ponto[0] * 10
    
    texto = (f"### Resultados em Z = {z_val:.2f} e t = {t_val:.2f}s:\n\n"
             f"💧 **Temperatura da Água:** {t_agua:.2f} °C\n\n"
             f"💨 **Temperatura do Ar:** {t_ar:.2f} °C\n\n"
             f"⚙️ **Condensador:** {t_cond:.2f} °C")
    
    z_plot = np.linspace(0, 1, 100)
    t_plot = np.ones(100) * t_val
    X_grafico = torch.tensor(np.vstack((z_plot, t_plot)).T, dtype=torch.float32)
    
    with torch.no_grad():
        y_grafico = net(X_grafico).numpy()
        
    plt.figure(figsize=(8, 5))
    plt.plot(z_plot, y_grafico[:, 1] * 10, 'b-', label='Temp. Água', linewidth=2)
    plt.plot(z_plot, y_grafico[:, 2] * 10, 'r--', label='Temp. Ar', linewidth=2)
    
    # CORREÇÃO AQUI: Agora desenha o comportamento real do Condensador
    plt.plot(z_plot, y_grafico[:, 0] * 10, 'g:', label='Condensador', linewidth=2)
    
    plt.plot(z_val, t_agua, 'kx', markersize=10, markeredgewidth=2, label='Seu Ponto')
    
    plt.title(f"Previsão da Máquina Desgastada (t = {t_val:.2f}s)")
    plt.xlabel("Altura Z")
    plt.ylabel("Temperatura (°C)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("temp_ui.png")
    plt.close()
    
    return texto, "temp_ui.png"

with gr.Blocks(theme=gr.themes.Soft()) as interface:
    gr.Markdown("# 🏭 Software Preditivo do Gêmeo Digital Calibrado")
    with gr.Row():
        with gr.Column():
            z_slider = gr.Slider(0.0, 1.0, 0.5, step=0.01, label="Altura na Torre (Z)")
            t_slider = gr.Slider(0.0, 2.0, 1.5, step=0.1, label="Tempo (t)")
            btn = gr.Button("Prever", variant="primary")
            resultado_texto = gr.Markdown("Aguardando execução...")
        with gr.Column():
            resultado_grafico = gr.Image(type="filepath", label="Gráfico Preditivo")
            
    btn.click(fn=prever_temperatura, inputs=[z_slider, t_slider], outputs=[resultado_texto, resultado_grafico])

if __name__ == "__main__":
    interface.launch(inbrowser=True)