Z_T = 1.0    
T_MAX = 2.0    

# Constantes termodinâmicas (Escalonadas: valor real / 10)
C_PW = 1.0; C_PA = 0.24; C_PV = 0.45; H_VAP = 2.5
V_C = 1.0; 

# CORREÇÕES CRÍTICAS AQUI:
ALPHA_C = 1.0 # Aumentamos a potência de troca térmica do Condensador
T_SAT_VAPOR = 5.5 # Vapor superaquecido a 55 °C (para conseguir aquecer a água até aos 40 °C)

T_G_AMB = 2.0; Y_W_AMB = 0.01

# Parâmetros da Torre Única
TORRE_PARAMS = {
    'h_g_ah': 0.5, 
    'G_B': 1.0, 
    'L_in': 1.0
}