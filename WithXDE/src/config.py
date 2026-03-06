# Geometria e Tempo
Z_T = 1.0       # Altura das torres
L_c = 1.0       # Comprimento do condensador
T_MAX = 2.0     # Tempo máximo de simulação

# Constantes físicas
C_PW = 1.0; C_PA = 0.24; C_PV = 0.45; H_VAP = 2.5
V_C = 1.0; ALPHA_C = 0.5; T_SAT_VAPOR = 1.0
T_G_AMB = 0.2; Y_W_AMB = 0.1

# Parâmetros das 3 Torres
TORRES_PARAMS = [
    {'k_y_am': 0.8, 'h_g_ah': 0.5, 'G_B': 1.0, 'L_in': 1.0}, 
    {'k_y_am': 1.0, 'h_g_ah': 0.6, 'G_B': 1.2, 'L_in': 1.0}, 
    {'k_y_am': 0.7, 'h_g_ah': 0.4, 'G_B': 0.9, 'L_in': 1.0}  
]