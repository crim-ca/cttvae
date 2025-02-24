import torch 
import torch.nn as nn

class TransformerGenerator(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_heads=4, num_layers=2):
        super (TransformerGenerator, self).__init__()

        # Embedding layer inputs
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output layer (reconstruct full feature set including target)
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, cond_vector=None):
        """Conditioning is optional, can be appended or concatenated to input"""
        x = self.embedding(x)
        if cond_vector is not None:
            # x = torch.cat([x, cond_vector], dim=-1)
            x = x + cond_vector
        x = self.encoder(x)
        x = self.output_layer(x)
        return x
    
if __name__ == "__main__":
    model = TransformerGenerator(input_dim=7) # 7 features including target
    print(model)