import numpy as np
import pandas as pd
import torch.utils.data as Data
import matplotlib.pyplot as plt
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import torch.nn.init as init
import random
import copy
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.optim as optim
import time
import matplotlib.font_manager as fm

def reset_random_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")
if device.type == 'cuda':
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

def initialize_weights(m):
    if isinstance(m, nn.Linear):
        init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, MultiHeadAttention):
        nn.init.xavier_uniform_(m.W_Q.weight)
        nn.init.xavier_uniform_(m.W_K.weight)
        nn.init.xavier_uniform_(m.W_V.weight)
        nn.init.xavier_uniform_(m.fc.weight)

data = pd.read_csv(r'08269000_05_model_output.txt', delimiter=r'\s+')
data = data.fillna(0)

def set_d_model(d_model_code):
    d_model_mapping = {
        1: 64,
        2: 80,
        3: 96
    }
    return d_model_mapping.get(d_model_code, 64)

def set_n_heads(n_heads_code):
    n_heads_mapping = {
        1: 2,
        2: 4,
        3: 8
    }
    return n_heads_mapping.get(n_heads_code, 4)

def set_learning_rate(learning_rate_code):
    learning_rate_mapping = {
        1: 0.00001,
        2: 0.0001,
        3: 0.001,
        4: 0.01
    }
    return learning_rate_mapping.get(learning_rate_code, 0.0001)

def set_src_len(src_len_code):
    src_len_mapping = {
        1: 30,
        2: 60,
        3: 90
    }
    return src_len_mapping.get(src_len_code, 30)

def set_batch_size(batch_size_code):
    batch_size_mapping = {
        1: 16,
        2: 32,
        3: 64,
        4: 128,
        5: 256
    }
    return batch_size_mapping.get(batch_size_code, 16)

def set_dropout_rate(dropout_rate_code):
    dropout_rate_mapping = {
        1: 0.1,
        2: 0.2,
        3: 0.3,
        4: 0.4,
        5: 0.5
    }
    return dropout_rate_mapping.get(dropout_rate_code, 0.1)

optimizer_choices = {
    1: optim.SGD,
    2: optim.Adam,
    3: optim.RMSprop
}

start_time = time.time()

num_epochs = 100
pred_len = 7
src_size = 4
tgt_size = 1

def get_subsequence_mask(seq_len, pt):
    if pt == 0:
        subsequence_mask = torch.zeros((seq_len, seq_len)).to(device)
        subsequence_mask[:, -pred_len:] = float("-inf")
    elif pt == 1:
        subsequence_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1).to(device)
    else:
        raise RuntimeError(f"Not such subsequence mask decode_mode:{pt}.")

    return subsequence_mask

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, Q, K, V, mask):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(
            torch.tensor(d_head, dtype=torch.float32))

        if mask is not None:
            scores += mask
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context

class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.fc = nn.Linear(d_model, d_model, bias=False)

    def forward(self, input_Q, input_K, input_V, mask):
        batch_size = input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, n_heads, d_head).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, n_heads, d_head).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, n_heads, d_head).transpose(1, 2)

        context = ScaledDotProductAttention()(Q, K, V, mask)
        context = context.transpose(1, 2).reshape(batch_size, -1, n_heads * d_head)
        output = self.fc(context)
        return output

class FeedForward(nn.Module):
    def __init__(self):
        super(FeedForward, self).__init__()
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, inputs):
        output = self.feed_forward(inputs)
        return output

class EncoderLayer(nn.Module):
    def __init__(self):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MultiHeadAttention()
        self.ffn = FeedForward()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, enc_layer_inputs, enc_self_attn_mask):
        residual1 = enc_layer_inputs.clone()
        enc_self_attn_outputs = self.enc_self_attn(enc_layer_inputs, enc_layer_inputs, enc_layer_inputs,
                                                   enc_self_attn_mask)
        outputs1 = self.norm1(enc_self_attn_outputs + residual1)

        residual2 = outputs1.clone()
        ffn_outputs = self.ffn(outputs1)
        ffn_outputs = self.dropout(ffn_outputs)
        outputs2 = self.norm2(ffn_outputs + residual2)

        return outputs2

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n_enc_dec_layers)])

    def forward(self, enc_inputs, enc_self_attn_mask):
        enc_outputs = enc_inputs.clone()
        for layer in self.layers:
            enc_outputs = layer(enc_outputs, enc_self_attn_mask)
        return enc_outputs

class DecoderLayer(nn.Module):
    def __init__(self):
        super(DecoderLayer, self).__init__()
        self.dec_self_attn = MultiHeadAttention()
        self.norm1 = nn.LayerNorm(d_model)
        self.dec_enc_attn = MultiHeadAttention()
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward()
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, dec_layer_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask):
        residual1 = dec_layer_inputs.clone()
        dec_self_attn_outputs = self.dec_self_attn(dec_layer_inputs, dec_layer_inputs, dec_layer_inputs,
                                                   dec_self_attn_mask)
        outputs1 = self.norm1(dec_self_attn_outputs + residual1)

        residual2 = outputs1.clone()
        dec_enc_attn_outputs = self.dec_enc_attn(outputs1, enc_outputs, enc_outputs, dec_enc_attn_mask)
        outputs2 = self.norm2(dec_enc_attn_outputs + residual2)

        residual3 = outputs2.clone()
        ffn_outputs = self.ffn(outputs2)
        ffn_outputs = self.dropout(ffn_outputs)
        outputs3 = self.norm3(ffn_outputs + residual3)

        return outputs3

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(n_enc_dec_layers)])

    def forward(self, dec_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask):
        dec_outputs = dec_inputs.clone()
        for layer in self.layers:
            dec_outputs = layer(dec_outputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask)
        return dec_outputs

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.src_pos_emb = nn.Embedding(src_len, d_model)
        self.tgt_pos_emb = nn.Embedding(tgt_len, d_model)
        self.src_linear = nn.Linear(src_size, d_model)
        self.tgt_linear = nn.Linear(tgt_size, d_model)

        self.encoder = Encoder()
        self.decoder = Decoder()
        self.linear_project = nn.Linear(d_model, tgt_size)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, src, tgt, training=True):
        batch_size = src.shape[0]
        src_position = torch.tensor(range(src_len)).unsqueeze(0).repeat(batch_size, 1).to(device)
        tgt_position = torch.tensor(range(tgt_len)).unsqueeze(0).repeat(batch_size, 1).to(device)

        src_inputs = self.src_pos_emb(src_position) + self.src_linear(src)
        tgt_inputs = self.tgt_pos_emb(tgt_position) + self.tgt_linear(tgt)

        enc_self_attn_mask = None
        enc_outputs = self.encoder(src_inputs, enc_self_attn_mask)

        if training:
            dec_self_attn_mask = get_subsequence_mask(tgt_len, pt=0)
        else:
            dec_self_attn_mask = get_subsequence_mask(tgt_len, pt=1)

        dec_enc_attn_mask = None
        dec_outputs = self.decoder(tgt_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask)

        project_outputs = self.linear_project(dec_outputs)

        return project_outputs

csv_file_path = '100个方案.csv'
df = pd.read_csv(csv_file_path)

metrics_df = pd.DataFrame(columns=['Iteration', 'MSE', 'NSE', 'RMSE', 'MAE'])

for index, row in df.iterrows():
    reset_random_seeds()
    d_model = set_d_model(row['d_model'])
    n_heads = set_n_heads(row['n_heads'])
    assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
    d_head = d_model // n_heads
    n_enc_dec_layers = row['n_enc_dec_layers']
    d_ff = row['d_ff']
    processing_method = row['processing_method']
    learning_rate = set_learning_rate(row['learning_rate'])
    src_len = set_src_len(row['src_len'])
    tgt_len = src_len + pred_len
    batch_size = set_batch_size(row['batch_size'])
    dropout_rate = set_dropout_rate(row['dropout_rate'])

    model = Transformer().to(device)
    model.apply(initialize_weights)
    selected_optimizer = optimizer_choices.get(row['optimizer'], optim.SGD)
    optimizer = selected_optimizer(model.parameters(), lr=learning_rate, weight_decay=0.001)

    data_x = data[['SWE', 'PRCP', 'TAIR', 'PET']].values
    data_y = data[['OBS_RUN']].values

    print(data_x.shape, data_y.shape)
    print("数据一共有", len(data_y), "天")

    total_size = len(data_y)

    train_size = int(total_size * 0.8)
    val_size = int(total_size * 0.1)
    test_size = total_size - train_size - val_size

    train_data_x = data_x[:train_size]
    train_data_y = data_y[:train_size]

    val_data_x = data_x[train_size:train_size + val_size]
    val_data_y = data_y[train_size:train_size + val_size]

    test_data_x = data_x[-test_size:]
    test_data_y = data_y[-test_size:]

    if processing_method == 1:
        scaler = StandardScaler()
        train_data_x = scaler.fit_transform(
            train_data_x)
        val_data_x = scaler.transform(val_data_x)
        test_data_x = scaler.transform(test_data_x)
    elif processing_method == 2:
        scaler = MinMaxScaler()
        train_data_x = scaler.fit_transform(train_data_x)
        val_data_x = scaler.transform(val_data_x)
        test_data_x = scaler.transform(test_data_x)

    if np.isnan(train_data_x).any() or np.isnan(val_data_x).any() or np.isnan(test_data_x).any():
        print("Warning: NaN values found in data_x")
        train_data_x = np.nan_to_num(train_data_x)
        val_data_x = np.nan_to_num(val_data_x)
        test_data_x = np.nan_to_num(test_data_x)

    if np.isnan(train_data_y).any() or np.isnan(val_data_y).any() or np.isnan(test_data_y).any():
        print("Warning: NaN values found in data_y")
        train_data_y = np.nan_to_num(train_data_y)
        val_data_y = np.nan_to_num(val_data_y)
        test_data_y = np.nan_to_num(test_data_y)

    data_sl_x = []
    data_pl_y = []

    for i in range(len(train_data_y) - src_len - pred_len + 1):
        data_sl_x.append(train_data_x[i:i + src_len])
        data_pl_y.append(train_data_y[i:i + src_len + pred_len])

    val_data_sl_x = []
    val_data_pl_y = []
    for i in range(len(val_data_y) - src_len - pred_len + 1):
        val_data_sl_x.append(val_data_x[i:i + src_len])
        val_data_pl_y.append(val_data_y[i:i + src_len + pred_len])

    test_data_sl_x = []
    test_data_pl_y = []
    for i in range(len(test_data_y) - src_len - pred_len + 1):
        test_data_sl_x.append(test_data_x[i:i + src_len])
        test_data_pl_y.append(test_data_y[i:i + src_len + pred_len])

    class TimeSeriesDataSet(Data.Dataset):
        def __init__(self, data_inputs, data_targets):
            self.inputs = torch.FloatTensor(data_inputs)
            self.targets = torch.FloatTensor(data_targets)

        def __getitem__(self, index):
            return self.inputs[index], self.targets[index]

        def __len__(self):
            return len(self.inputs)

    train_dataset = TimeSeriesDataSet(data_sl_x, data_pl_y)
    train_loader = Data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TimeSeriesDataSet(val_data_sl_x, val_data_pl_y)
    val_loader = Data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    test_dataset = TimeSeriesDataSet(test_data_sl_x, test_data_pl_y)
    test_loader = Data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion = nn.L1Loss()

    train_losses = []
    val_losses = []
    min_val_losses = []
    should_stop = False

    min_val_loss_epochs = []
    last_min_epoch = -1

    min_val_loss_info = []

    best_model_params = None
    best_val_loss = float('inf')
    best_epoch = -1

    for epoch in range(num_epochs):
        model.train()
        epoch_tra_losses = []

        for inputs, targets in train_loader:
            inputs = inputs.float().to(device)
            targets = targets.float().to(device)
            batch_size = inputs.shape[0]

            y_past = targets[:, :src_len, :]
            y_target = targets[:, src_len:src_len + pred_len, :]

            tgt = torch.cat((y_past, y_target), dim=1)

            outputs = model(inputs, tgt, training=True)
            outputs = outputs[:, -pred_len - 1:-1, :]
            optimizer.zero_grad()
            loss = criterion(outputs, y_target)

            current_loss = loss.item()
            epoch_tra_losses.append(current_loss)

            loss.backward()
            optimizer.step()

        median_epoch_loss = np.median(epoch_tra_losses)
        train_losses.append(median_epoch_loss)

        model.eval()
        epoch_val_losses = []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.float().to(device)
                targets = targets.float().to(device)
                batch_size = inputs.shape[0]

                y_past = targets[:, :src_len, :]
                y_target = targets[:, src_len:src_len + pred_len, :]

                tgt = torch.zeros((batch_size, tgt_len, tgt_size), device=device)
                tgt[:, :src_len, :] = y_past

                for i in range(src_len, tgt_len):
                    decoder_predict = model(inputs, tgt, training=False)
                    tgt[:, i, :] = decoder_predict[:, i - 1, :]

                outputs = tgt[:, -pred_len:, :]
                loss = criterion(outputs, y_target)

                current_loss = loss.item()
                epoch_val_losses.append(current_loss)

        median_val_epoch_loss = np.median(epoch_val_losses)
        val_losses.append(median_val_epoch_loss)

        print(f'Epoch [{epoch + 1}/{num_epochs}],   Median Train Batch Loss: {median_epoch_loss:.4f}, '
              f'Median Validation Batch Loss: {median_val_epoch_loss:.4f}')

        if median_val_epoch_loss < best_val_loss:
            best_val_loss = median_val_epoch_loss
            best_model_params = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), f'{index + 1}-best_model.pth')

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
                        plt.figure()
                        plt.plot(train_losses, label='Avg Train Batch Loss')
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
        plt.plot(train_losses, label='Avg Train Batch Loss')
        plt.plot(val_losses, label='Avg Validation Batch Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title(f'Loss per Epoch for Hyperparameter Set {index + 1}')
        plt.legend()
        plt.savefig(
            f'{index + 1}-loss.png')
        plt.close()

    model = Transformer().to(device)
    model.load_state_dict(best_model_params)
    model.eval()

    predicted_values = []
    actual_values = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.float().to(device)
            targets = targets.float().to(device)

            batch_size = inputs.shape[0]
            y_past = targets[:, :src_len, :]
            y_target = targets[:, src_len:src_len + pred_len, :]

            tgt = torch.zeros((batch_size, tgt_len, tgt_size), device=device)
            tgt[:, :src_len, :] = y_past

            for i in range(src_len, tgt_len):
                decoder_predict = model(inputs, tgt, training=False)
                tgt[:, i, :] = decoder_predict[:, i - 1, :]
            outputs = tgt[:, -pred_len:, :]

            predicted_values.extend(outputs.cpu().numpy())
            actual_values.extend(y_target.cpu().numpy())

    actual_values = np.array(actual_values)
    predicted_values = np.array(predicted_values)
    actual_values = actual_values.reshape(actual_values.shape[0], actual_values.shape[1])
    predicted_values = predicted_values.reshape(predicted_values.shape[0], predicted_values.shape[1])

    mse = mean_squared_error(actual_values, predicted_values)
    nse = 1 - (mse / np.var(actual_values))
    rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
    mae = mean_absolute_error(actual_values, predicted_values)

    print('MSE:', mse)
    print('NSE:', nse)
    print('RMSE:', rmse)
    print('MAE:', mae)

    current_metrics = {'Iteration': index + 1, 'MSE': mse, 'NSE': nse, 'RMSE': rmse, 'MAE': mae}
    metrics_df = pd.concat([metrics_df, pd.DataFrame([current_metrics])], ignore_index=True)

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"代码运行时间: {execution_time:.2f} 秒")

    plt.figure(figsize=(10, 5))
    plt.plot(actual_values[:,-1], label='实测值', color='k', linewidth=1.0)
    plt.plot(predicted_values[:,-1], label='Transformer', color='b', linewidth=1.0)
    plt.xlabel('时间(天)')
    plt.ylabel('径流深度(mm)')
    plt.title(f"Transformer预测7天结果")
    plt.tick_params(direction='in', length=6, width=1)
    plt.legend(loc='upper right')
    plt.savefig(
        f'{index + 1}-prediction.png')
    plt.close()

    actual_values = actual_values[:, -1]
    predicted_values = predicted_values[:, -1]

    results = pd.DataFrame({
        'Target': actual_values,
        'Prediction': predicted_values
    })

    results.to_csv(f'{index + 1}-UD-predictions.csv', index=False)
    print(f"{index + 1}Results saved to predictions.csv")

metrics_df_rounded = metrics_df.round(6)
metrics_df_rounded.to_csv('transformer结果.csv', index=False)
