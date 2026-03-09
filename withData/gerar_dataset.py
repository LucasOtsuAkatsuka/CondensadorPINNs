import numpy as np
import pandas as pd

def gerar_dados():
    print("A gerar dados sintéticos dos sensores da fábrica...")
    np.random.seed(42)
    
    n_pontos = 100
    Z_sensores = np.random.uniform(0, 1, n_pontos)
    t_sensores = np.random.uniform(0, 2, n_pontos)
    
    # CORREÇÃO: Usamos uma equação exponencial para os dados falsos.
    # Assim, os dados terão o formato de "barriga natural" que a física termodinâmica exige,
    # evitando que a Rede Neural entre em conflito.
    
    # A água desce de 4.0 (topo) para 3.0 (fundo) exponencialmente + ruído do sensor
    T_Agua = 3.0 + (4.0 - 3.0) * (np.exp(2 * Z_sensores) - 1) / (np.exp(2) - 1) + np.random.normal(0, 0.05, n_pontos)
    
    # O ar sobe de 2.0 (fundo) para 3.2 (topo) exponencialmente + ruído
    T_Ar = 2.0 + (3.2 - 2.0) * (np.exp(2 * Z_sensores) - 1) / (np.exp(2) - 1) + np.random.normal(0, 0.05, n_pontos)
    
    df = pd.DataFrame({'Z': Z_sensores, 't': t_sensores, 'T_L': T_Agua, 'T_G': T_Ar})
    df.to_csv("dados_sensores.csv", index=False)
    print("Ficheiro 'dados_sensores.csv' atualizado com curvas termodinâmicas!")

if __name__ == "__main__":
    gerar_dados()