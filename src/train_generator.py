import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.transformer_generator import TransformerGenerator
from src.data_preprocessing import load_data, preprocess_data

df = load_data("data.csv")
df = preprocess_data(df)

X_tensor = torch.tensor(df.values, dtype=torch.float32)

train_dataset = TensorDataset(X_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

input_dim = df.shape[1]
model = TransformerGenerator(input_dim=input_dim)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for X_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, X_batch) # reconstruction loss
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
    print(f"Epoch {epoch+1}, Loss: {running_loss/len(train_loader)}")

torch.save(model.state_dict(), "models/transformer_generator.pth")
print("Model saved!")