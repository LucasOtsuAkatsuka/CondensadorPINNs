import torch

# =========================================================================
# Configurações Globais e Parâmetros do Sistema
# =========================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Z_T = 1.0    
L_c = 1.0       
T_MAX = 2.0     

C_PW = 1.0      
C_PA = 0.24     
C_PV = 0.45     
H_VAP = 2.5     

TORRES_PARAMS = [
    {'k_y_am': 0.8, 'h_g_ah': 0.5, 'G_B': 1.0, 'L_in': 1.0},
    {'k_y_am': 1.0, 'h_g_ah': 0.6, 'G_B': 1.2, 'L_in': 1.0},
    {'k_y_am': 0.7, 'h_g_ah': 0.4, 'G_B': 0.9, 'L_in': 1.0} 
]

T_G_AMB = 0.2   
Y_W_AMB = 0.1   

V_C = 1.0       
ALPHA_C = 0.5   
T_SAT_VAPOR = 1.0