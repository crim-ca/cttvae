# import torch
# import numpy as np
# from src.transformer_generator import TransformerGenerator
# from src.data_preprocessing import load_data, preprocess_data

# df = load_data("data.csv")
# X_real = preprocess_data(df)

# input_dim = X_real.shape[1]
# model = TransformerGenerator(input_dim=input_dim)
# model.load_state_dict(torch.load("models/transformer_generator.pth"))
# model.eval()

# # Generate synthetic samples for a specific class (oversampling)
# def generate_synthetic_samples(target_class=0, num_samples=1000):
#     """Generate synthetic samples for a specific class"""

#     # Encode target class
#     target_class_encoded = target_encoder.transform([[target_class]]).flatten()

#     noise = torch.randn(num_samples, input_dim - len(target_class_encoded)) # keep space for target class

#     # append target conditioning 
#     condition_tensor = torch.tensor(np.tile(target_class_encoded, (num_samples, 1)), dtype=torch.float32)
#     input_tensor = torch.cat((noise, condition_tensor), dim=-1)

#     # generate synthetic data
#     synthetic_data = model(input_tensor).detach().numpy()

#     # convert back to original scale
#     synthetic_data_unscaled = scaler.inverse_transform(synthetic_data)

#     return synthetic_data_unscaled

# # example: generate 1000 samples for target class 1
# minority_class = 1
# synthetic_minority_data = generate_synthetic_samples(target_class=minority_class, num_samples=1000)

# # save data
# np.savetxt(f"synthetic_data_class_{minority_class}.csv", synthetic_minority_data, delimiter=",")
# print(f"Synthetic data for class {minority_class} generated and saved!")