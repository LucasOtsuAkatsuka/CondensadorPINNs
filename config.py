import torch

# =========================================================================
# Configurações Globais e Parâmetros do Sistema
# =========================================================================

# Dispositivo de processamento
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parâmetros Espaciais e Temporais
Z_T = 1.0       # Altura normalizada das torres (z=0 fundo, z=1 topo)
L_c = 1.0       # Comprimento normalizado do condensador
T_MAX = 2.0     # Tempo máximo de simulação

# Constantes Físicas Termodinâmicas (Escalonadas para estabilidade da PINN)
C_PW = 1.0      # Calor específico da água
C_PA = 0.24     # Calor específico do ar seco
C_PV = 0.45     # Calor específico do vapor de água
H_VAP = 2.5     # Entalpia de vaporização latente escalonada

# Parâmetros das 3 Torres (Baseado em Jayaweera et al. 2022 / Restrepo-Reyes)
# k_y_am: Coeficiente volumétrico de transferência de massa
# h_g_ah: Coeficiente volumétrico de transferência de calor
# G_B: Taxa de fluxo de ar seco
# L_in: Taxa de fluxo de água de entrada
TORRES_PARAMS = [
    {'k_y_am': 0.8, 'h_g_ah': 0.5, 'G_B': 1.0, 'L_in': 1.0}, # Torre 1
    {'k_y_am': 1.0, 'h_g_ah': 0.6, 'G_B': 1.2, 'L_in': 1.0}, # Torre 2
    {'k_y_am': 0.7, 'h_g_ah': 0.4, 'G_B': 0.9, 'L_in': 1.0}  # Torre 3
]

# Condições Ambiente e Saturação
T_G_AMB = 0.2   # Temperatura do ar de entrada (Fundo da torre, z=0)
Y_W_AMB = 0.1   # Razão de umidade do ar de entrada (Fundo, z=0)

# Parâmetros do Condensador
V_C = 1.0       # Velocidade de escoamento da água no condensador
ALPHA_C = 0.5   # Condutância térmica global
T_SAT_VAPOR = 1.0 # Temperatura de saturação do vapor no condensador