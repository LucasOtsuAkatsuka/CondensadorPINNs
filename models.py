import torch.nn as nn

# =========================================================================
# Estruturas das Redes Neurais Profundas (PINNs)
# =========================================================================

class MLP(nn.Module):
    """
    Multilayer Perceptron genérico para aproximação de funções contínuas.
    Utiliza ativação Tanh para garantir derivadas de segunda ordem contínuas.
    """
    def __init__(self, input_dim, output_dim, hidden_layers=5, neurons=40):
        super(MLP, self).__init__()
        layers = [nn.Linear(input_dim, neurons), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons, neurons))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(neurons, output_dim))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)