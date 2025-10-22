import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import matplotlib.pyplot as plt
import warnings
import torch.nn.init as init
import copy
import os

warnings.filterwarnings("ignore")

import time

def reset_random_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
file_path = "训练集.xlsx"  # Please replace the path with your actual file path
data = pd.read_excel(file_path)

target_column = "NSE"
feature_columns = [col for col in data.columns if col != target_column and col != "NaN"]

X = data[feature_columns].values
y = data[target_column].values

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

def initialize_weights(m):
    if isinstance(m, nn.Linear):
        init.kaiming_uniform_(m.weight.data, nonlinearity='relu')
        init.constant_(m.bias.data, 0)

def set_learning_rate(learning_rate_code):
    learning_rate_mapping = {
        1: 0.00001,
        2: 0.0001,
        3: 0.001,
        4: 0.01
    }
    return learning_rate_mapping.get(learning_rate_code, 0.0001)

optimizer_choices = {
    1: optim.SGD,
    2: optim.Adam,
    3: optim.RMSprop
}

start_time = time.time()

input_size = X_train.shape[1]
output_size = 1
num_epochs = 500

class MLP(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super(MLP, self).__init__()

        layers = []
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        layers.append(nn.ReLU())

        for i in range(1, len(hidden_sizes)):
            layers.append(nn.Linear(hidden_sizes[i - 1], hidden_sizes[i]))
            layers.append(nn.ReLU())

        layers.append(nn.Linear(hidden_sizes[-1], output_size))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x.reshape(x.shape[0], -1))

csv_file_path = 'mlp 100个方案.csv'
df = pd.read_csv(csv_file_path)

save_path = os.path.join('', 'transformer 预测.xlsx')

results = []

for index, row in df.iterrows():
    reset_random_seeds()
    num_hidden_layers = row['number_of_hidden_layers']
    neurons_per_layer = row['number_of_neurons_per_layer']
    hidden_sizes = [neurons_per_layer] * num_hidden_layers
    learning_rate = set_learning_rate(row['learning_rate'])

    model = MLP(input_size, hidden_sizes, output_size).to(device)
    model.apply(initialize_weights)
    selected_optimizer = optimizer_choices.get(row['optimizer'], optim.SGD)
    optimizer = selected_optimizer(model.parameters(), lr=learning_rate, weight_decay=0.001)

    criterion = nn.L1Loss()

    val_losses = []
    min_val_losses = []
    should_stop = False

    min_val_loss_epochs = []
    last_min_epoch = -1

    min_val_loss_info = []

    best_model_params = None
    best_val_loss = float('inf')
    best_epoch = -1
    epoch_losses = []

    for epoch in range(num_epochs):
        model.train()

        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)

        current_loss = loss.item()
        epoch_losses.append(current_loss)

        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)

            current_loss = val_loss.item()
            val_losses.append(current_loss)

        print(f"Epoch {epoch + 1}/{num_epochs}, Training Loss: {current_loss:.4f}, Validation Loss: {val_loss.item():.4f}")

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_model_params = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 10 == 0:
            last_ten_val_losses = val_losses[-10:]
            min_loss = min(last_ten_val_losses)
            min_loss_index = last_ten_val_losses.index(min_loss)
            min_loss_epoch = epoch - (9 - min_loss_index)
            min_val_loss_info.append((min_loss, min_loss_epoch))

            if len(min_val_loss_info) >= 3:
                A_loss, A_epoch = min_val_loss_info[-3]
                B_loss, B_epoch = min_val_loss_info[-2]
                C_loss, C_epoch = min_val_loss_info[-1]

                if B_loss < A_loss and B_loss < C_loss and A_epoch < B_epoch < C_epoch:
                    should_stop = True
                    stop_epoch = B_epoch
                    print(f"Early stopping at epoch {stop_epoch + 1}")

                    if should_stop:
                        if best_model_params is None:
                            best_model_params = model.state_dict()
                        plt.figure()
                        plt.plot(epoch_losses, label='Avg Train Batch Loss')
                        plt.plot(val_losses, label='Avg Validation Batch Loss')
                        plt.xlabel('Epochs')
                        plt.ylabel('Loss')
                        plt.title(f'Loss per Epoch for Hyperparameter Set {index + 1}')
                        plt.legend()
                        plt.savefig(
                            f'{index + 1}-loss.png')
                        plt.close()
                        break

    if not should_stop:
        plt.figure()
        plt.plot(epoch_losses, label='Avg Train Batch Loss')
        plt.plot(val_losses, label='Avg Validation Batch Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title(f'Loss per Epoch for Hyperparameter Set {index + 1}')
        plt.legend()
        plt.savefig(
            f'{index + 1}-loss.png')
        plt.close()

    model = MLP(input_size, hidden_sizes, output_size).to(device)

    if best_model_params is None:
        print("No best model found, using the final model parameters.")
        best_model_params = model.state_dict()
    else:
        model.load_state_dict(best_model_params)

    def predict_best_hyperparams(model, scaler, input_data):
        input_data = scaler.transform(input_data)
        input_tensor = torch.tensor(input_data, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            predictions = model(input_tensor).squeeze().numpy()

        return predictions

    new_file_path = "transformer 2000个方案.csv"
    new_data = pd.read_csv(new_file_path)[feature_columns].values

    predictions = predict_best_hyperparams(model, scaler, new_data)

    best_index = predictions.argmax()
    print(f"最佳方案索引：{best_index}")
    print(f"最佳方案预测精度：{predictions[best_index]}")

    best_hyperparams = new_data[best_index]
    print(f"最佳超参数方案：{best_hyperparams}")

    results.append({'最佳方案索引': best_index, '最佳方案预测精度': predictions[best_index], '最佳超参数方案': best_hyperparams})

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"代码运行时间: {execution_time:.2f} 秒")

df = pd.DataFrame(results)

df.to_excel(save_path, index=False, engine='openpyxl')
print(f'Results saved to {save_path}')
