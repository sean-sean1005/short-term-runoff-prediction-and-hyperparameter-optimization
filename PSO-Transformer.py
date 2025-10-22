# Please run in the first cell of the Notebook
!pip install pyswarms

# Verify if the installation was successful
try:
    from pyswarms.single import GlobalBestPSO
    print("pyswarms 成功安装!")
except ImportError:
    print("安装失败，尝试备用方案...")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import pandas as pd
import torch.utils.data as Data
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.font_manager as fm
import time

try:
    from pyswarms.single import GlobalBestPSO

    PSO_AVAILABLE = True
except ImportError:
    PSO_AVAILABLE = False
    print("pyswarms库未安装，将使用备用的简单PSO实现")

    class SimplePSO:
        def __init__(self, n_particles, dimensions, options, bounds):
            self.n_particles = n_particles
            self.dimensions = dimensions
            self.options = options
            self.bounds = np.array(bounds)

            self.swarm_position = np.random.uniform(low=self.bounds[0], high=self.bounds[1],
                                                    size=(n_particles, dimensions))
            self.pbest_position = self.swarm_position.copy()
            self.pbest_cost = np.full(n_particles, np.inf)
            self.gbest_position = None
            self.gbest_cost = np.inf

            self.w = options.get('w', 0.9)
            self.c1 = options.get('c1', 0.5)
            self.c2 = options.get('c2', 0.3)

            self.velocity = np.random.uniform(low=-1, high=1, size=(n_particles, dimensions))

        def optimize(self, objective_func, iters):
            for i in range(iters):
                costs = objective_func(self.swarm_position)

                mask = costs < self.pbest_cost
                self.pbest_position[mask] = self.swarm_position[mask]
                self.pbest_cost[mask] = costs[mask]

                min_idx = np.argmin(costs)
                if costs[min_idx] < self.gbest_cost:
                    self.gbest_position = self.swarm_position[min_idx].copy()
                    self.gbest_cost = costs[min_idx]

                r1 = np.random.rand(self.n_particles, self.dimensions)
                r2 = np.random.rand(self.n_particles, self.dimensions)

                self.velocity = (self.w * self.velocity +
                                 self.c1 * r1 * (self.pbest_position - self.swarm_position) +
                                 self.c2 * r2 * (self.gbest_position - self.swarm_position))

                self.swarm_position += self.velocity

                for dim in range(self.dimensions):
                    self.swarm_position[:, dim] = np.clip(self.swarm_position[:, dim],
                                                          self.bounds[0, dim],
                                                          self.bounds[1, dim])

            return self.gbest_cost, self.gbest_position

    GlobalBestPSO = SimplePSO

warnings.filterwarnings("ignore")

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")
if device.type == 'cuda':
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

data = pd.read_csv(r'08269000_05_model_output.txt', delimiter=r'\s+')
data = data.fillna(0)

start_time = time.time()

raw_data_x = data[['SWE', 'PRCP', 'TAIR', 'PET']].values
raw_data_y = data[['OBS_RUN']].values

print(raw_data_x.shape, raw_data_y.shape)
print("数据一共有", len(raw_data_y), "天")

total_size = len(raw_data_y)

train_size = int(total_size * 0.8)
val_size = int(total_size * 0.1)
test_size = total_size - train_size - val_size

raw_train_data_x = raw_data_x[:train_size]
raw_train_data_y = raw_data_y[:train_size]

raw_val_data_x = raw_data_x[train_size:train_size + val_size]
raw_val_data_y = raw_data_y[train_size:train_size + val_size]

raw_test_data_x = raw_data_x[-test_size:]
raw_test_data_y = raw_data_y[-test_size:]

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
    def __init__(self, d_model, n_heads):
        super(ScaledDotProductAttention, self).__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model

    def forward(self, Q, K, V, mask):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / torch.sqrt(
            torch.tensor(self.d_head, dtype=torch.float32))

        if mask is not None:
            scores += mask
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.fc = nn.Linear(d_model, d_model, bias=False)

    def forward(self, input_Q, input_K, input_V, mask):
        batch_size = input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_head).transpose(1, 2)

        context = ScaledDotProductAttention(self.d_model, self.n_heads)(Q, K, V, mask)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_head)
        output = self.fc(context)
        return output

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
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
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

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
    def __init__(self, d_model, n_heads, d_ff, n_enc_dec_layers, dropout):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_dec_layers)])

    def forward(self, enc_inputs, enc_self_attn_mask):
        enc_outputs = enc_inputs.clone()
        for layer in self.layers:
            enc_outputs = layer(enc_outputs, enc_self_attn_mask)
        return enc_outputs

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super(DecoderLayer, self).__init__()
        self.dec_self_attn = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.dec_enc_attn = MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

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
    def __init__(self, d_model, n_heads, d_ff, dropout, n_enc_dec_layers):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_dec_layers)])

    def forward(self, dec_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask):
        dec_outputs = dec_inputs.clone()
        for layer in self.layers:
            dec_outputs = layer(dec_outputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask)
        return dec_outputs

class Transformer(nn.Module):
    def __init__(self, src_size, tgt_size, src_len, d_model, n_heads, d_ff, dropout, n_enc_dec_layers):
        super().__init__()
        self.src_len = src_len
        self.src_pos_emb = nn.Embedding(src_len, d_model)
        self.tgt_pos_emb = nn.Embedding(src_len + pred_len, d_model)
        self.src_linear = nn.Linear(src_size, d_model)
        self.tgt_linear = nn.Linear(tgt_size, d_model)

        self.encoder = Encoder(d_model, n_heads, d_ff, n_enc_dec_layers, dropout)
        self.decoder = Decoder(d_model, n_heads, d_ff, dropout, n_enc_dec_layers)
        self.linear_project = nn.Linear(d_model, tgt_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt, training=True):
        batch_size = src.shape[0]
        src_position = torch.tensor(range(self.src_len)).unsqueeze(0).repeat(batch_size, 1).to(device)
        tgt_position = torch.tensor(range(self.src_len + pred_len)).unsqueeze(0).repeat(batch_size, 1).to(device)

        src_inputs = self.src_pos_emb(src_position) + self.src_linear(src)
        tgt_inputs = self.tgt_pos_emb(tgt_position) + self.tgt_linear(tgt)

        enc_self_attn_mask = None
        enc_outputs = self.encoder(src_inputs, enc_self_attn_mask)

        if training:
            dec_self_attn_mask = get_subsequence_mask(self.src_len + pred_len, pt=0)
        else:
            dec_self_attn_mask = get_subsequence_mask(self.src_len + pred_len, pt=1)

        dec_enc_attn_mask = None
        dec_outputs = self.decoder(tgt_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask)

        project_outputs = self.linear_project(dec_outputs)

        return project_outputs

def train_model(model, train_loader, val_loader, optimizer, criterion, num_epochs=10, patience=3):
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        model.train()
        epoch_tra_losses = []
        for inputs, targets in train_loader:
            inputs = inputs.float().to(device)  # [batch_size,seq_len,features_dim]
            targets = targets.float().to(device)
            batch_size = inputs.shape[0]

            y_past = targets[:, :model.src_len, :]
            y_target = targets[:, model.src_len:model.src_len + pred_len, :]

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

                y_past = targets[:, :model.src_len, :]
                y_target = targets[:, model.src_len:model.src_len + pred_len, :]

                tgt = torch.zeros((batch_size, model.src_len + pred_len, 1), device=device)
                tgt[:, :model.src_len, :] = y_past

                for i in range(model.src_len, model.src_len + pred_len):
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
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(torch.load('best_model.pth'))
    return model, train_losses, val_losses

def prepare_data(processing_method, src_len):
    train_data_x = raw_train_data_x.copy()
    train_data_y = raw_train_data_y.copy()
    val_data_x = raw_val_data_x.copy()
    val_data_y = raw_val_data_y.copy()
    test_data_x = raw_test_data_x.copy()
    test_data_y = raw_test_data_y.copy()

    if processing_method == 1:
        scaler = StandardScaler()
        train_data_x = scaler.fit_transform(train_data_x)
        val_data_x = scaler.transform(val_data_x)
        test_data_x = scaler.transform(test_data_x)
    elif processing_method == 2:
        scaler = MinMaxScaler()
        train_data_x = scaler.fit_transform(train_data_x)
        val_data_x = scaler.transform(val_data_x)
        test_data_x = scaler.transform(test_data_x)
    else:
        raise ValueError(f"无效的处理方法: {processing_method}")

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

    return data_sl_x, data_pl_y, val_data_sl_x, val_data_pl_y, test_data_sl_x, test_data_pl_y, TimeSeriesDataSet

def pso_objective_function(params):
    n_particles = params.shape[0]
    losses = np.ones(n_particles) * 10000

    param_mapping = {
        'd_model': [64, 80, 96],
        'nhead': [2, 4, 8],
        'n_enc_dec_layers': list(range(2, 7)),
        'dim_feedforward': list(range(10, 301)),
        'dropout': [0.1, 0.2, 0.3, 0.4, 0.5],
        'lr': [0.01, 0.001, 0.0001, 0.00001],
        'batch_size': [16, 32, 64, 128, 256],
        'optimizer_choices': ['SGD', 'Adam', 'RMSprop'],
        'processing_method': [1, 2],
        'src_len': [30, 60, 90]
    }

    param_bounds = [len(v) - 1 for v in param_mapping.values()]

    for i in range(n_particles):
        try:
            clipped_params = np.clip(params[i], 0, param_bounds)
            param_indices = np.round(clipped_params).astype(int)

            d_model = param_mapping['d_model'][param_indices[0]]
            nhead = param_mapping['nhead'][param_indices[1]]
            n_enc_dec_layers = param_mapping['n_enc_dec_layers'][param_indices[2]]
            dim_feedforward = param_mapping['dim_feedforward'][param_indices[3]]
            dropout = param_mapping['dropout'][param_indices[4]]
            lr = param_mapping['lr'][param_indices[5]]
            batch_size = param_mapping['batch_size'][param_indices[6]]
            optimizer_name = param_mapping['optimizer_choices'][param_indices[7]]
            processing_method = param_mapping['processing_method'][param_indices[8]]
            src_len = param_mapping['src_len'][param_indices[9]]

            if d_model % nhead != 0:
                valid_nheads = []
                for nh in param_mapping['nhead']:
                    if d_model % nh == 0:
                        valid_nheads.append(nh)

                if valid_nheads:
                    nhead = min(valid_nheads, key=lambda x: abs(x - nhead))
                    print(f"粒子 {i + 1} 自动调整nhead为: {nhead} 以匹配d_model={d_model}")
                else:
                    nhead = 2
                    d_model = 64
                    print(f"粒子 {i + 1} 没有找到与d_model={d_model}匹配的nhead，使用默认值d_model=64, nhead=2")

            print(f"\n粒子 {i + 1} 参数:")
            print(f"  d_model: {d_model}, nhead: {nhead}, 层数: {n_enc_dec_layers}")
            print(f"  FF维度: {dim_feedforward}, dropout: {dropout}")
            print(f"  lr: {lr}, batch_size: {batch_size}, 优化器: {optimizer_name}")
            print(f"  处理方法: {processing_method}, src_len: {src_len}")

            data_sl_x, data_pl_y, val_data_sl_x, val_data_pl_y, _, _, TimeSeriesDataSet = prepare_data(
                processing_method, src_len
            )

            train_dataset = TimeSeriesDataSet(data_sl_x, data_pl_y)
            train_loader = Data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

            val_dataset = TimeSeriesDataSet(val_data_sl_x, val_data_pl_y)
            val_loader = Data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

            model = Transformer(
                src_size=src_size,
                tgt_size=tgt_size,
                src_len=src_len,
                d_model=d_model,
                n_enc_dec_layers=n_enc_dec_layers,
                n_heads=nhead,
                d_ff=dim_feedforward,
                dropout=dropout
            ).to(device)

            optimizer_map = {
                'SGD': optim.SGD,
                'Adam': optim.Adam,
                'RMSprop': optim.RMSprop
            }
            optimizer_class = optimizer_map[optimizer_name]
            optimizer = optimizer_class(model.parameters(), lr=lr)
            criterion = nn.L1Loss()

            model, _, val_losses = train_model(
                model, train_loader, val_loader, optimizer, criterion, num_epochs=10, patience=3
            )

            median_val_loss = np.median(val_losses) if val_losses else 10000
            losses[i] = median_val_loss
            print(f"  粒子验证损失: {median_val_loss:.6f}")

        except Exception as e:
            import traceback
            print(f"粒子 {i + 1} 错误: {str(e)}")
            print(traceback.format_exc())
            losses[i] = 10000

    return losses

def pso_optimization():
    n_dimensions = 10
    n_particles = 10
    n_iterations = 10

    param_counts = [len(v) for v in [
        [64, 80, 96],  # d_model
        [2, 4, 8],  # nhead
        list(range(2, 7)),  # n_enc_dec_layers
        list(range(10,301)),  # dim_feedforward
        [0.1, 0.2, 0.3, 0.4, 0.5],  # dropout
        [0.01, 0.001, 0.0001, 0.00001],  # lr
        [16, 32, 64, 128, 256],  # batch_size
        ['SGD', 'Adam', 'RMSprop'],  # optimizer_choices
        [1, 2],  # processing_method
        [30, 60, 90]  # src_len
    ]]

    bounds = (
        np.zeros(n_dimensions),
        np.array(param_counts) - 1
    )

    options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}

    optimizer = GlobalBestPSO(
        n_particles=n_particles,
        dimensions=n_dimensions,
        options=options,
        bounds=bounds
    )

    print("\n" + "=" * 50)
    print("开始粒子群优化")
    print("=" * 50)
    cost, pos = optimizer.optimize(pso_objective_function, iters=n_iterations, verbose=True)

    print("\n" + "=" * 50)
    print("粒子群优化结果")
    print("=" * 50)
    print(f"最佳验证损失: {cost:.6f}")
    print(f"最佳参数位置: {pos}")

    return pos, cost

metrics_df = pd.DataFrame(columns=['MSE', 'NSE', 'RMSE', 'MAE'])

best_position, best_cost = pso_optimization()

param_mapping = {
    'd_model': [64, 80, 96],
    'nhead': [2, 4, 8],
    'n_enc_dec_layers': list(range(2, 7)),
    'dim_feedforward': list(range(10, 301)),
    'dropout': [0.1, 0.2, 0.3, 0.4, 0.5],
    'lr': [0.01, 0.001, 0.0001, 0.00001],
    'batch_size': [16, 32, 64, 128, 256],
    'optimizer_choices': ['SGD', 'Adam', 'RMSprop'],
    'processing_method': [1, 2],
    'src_len': [30, 60, 90]
}

best_params = {}
param_indices = np.round(best_position).astype(int)

for i, key in enumerate(param_mapping.keys()):
    best_params[key] = param_mapping[key][param_indices[i]]

if best_params['d_model'] % best_params['nhead'] != 0:
    valid_nheads = []
    for nh in param_mapping['nhead']:
        if best_params['d_model'] % nh == 0:
            valid_nheads.append(nh)

    if valid_nheads:
        best_params['nhead'] = min(valid_nheads, key=lambda x: abs(x - best_params['nhead']))
        print(f"自动调整nhead为: {best_params['nhead']} 以匹配d_model={best_params['d_model']}")
    else:
        best_params['d_model'] = 64
        best_params['nhead'] = 2
        print(f"没有找到与d_model={best_params['d_model']}匹配的nhead，使用默认值d_model=64, nhead=2")

print("\n最佳超参数:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

print("\n使用最优参数准备数据...")
data_sl_x, data_pl_y, val_data_sl_x, val_data_pl_y, test_data_sl_x, test_data_pl_y, TimeSeriesDataSet = prepare_data(
    best_params['processing_method'], best_params['src_len']
)

src_len = best_params['src_len']
tgt_len = src_len + pred_len

batch_size = best_params['batch_size']

train_dataset = TimeSeriesDataSet(data_sl_x, data_pl_y)
train_loader = Data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)

val_dataset = TimeSeriesDataSet(val_data_sl_x, val_data_pl_y)
val_loader = Data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

test_dataset = TimeSeriesDataSet(test_data_sl_x, test_data_pl_y)
test_loader = Data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

optimizer_map = {
    'SGD': optim.SGD,
    'Adam': optim.Adam,
    'RMSprop': optim.RMSprop
}
optimizer_class = optimizer_map[best_params['optimizer_choices']]

print("\n使用最优参数构建模型...")
final_model = Transformer(
    src_size=src_size,
    tgt_size=tgt_size,
    src_len=best_params['src_len'],
    d_model=best_params['d_model'],
    n_enc_dec_layers=best_params['n_enc_dec_layers'],
    n_heads=best_params['nhead'],
    d_ff=best_params['dim_feedforward'],
    dropout=best_params['dropout']
).to(device)

optimizer = optimizer_class(final_model.parameters(), lr=best_params['lr'])
criterion = nn.L1Loss()

print("开始训练最终模型...")
final_model, train_losses, val_losses = train_model(
    final_model, train_loader, val_loader, optimizer, criterion, num_epochs=100, patience=10
)

final_model.eval()

predicted_values = []
actual_values = []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.float().to(device)
        targets = targets.float().to(device)

        batch_size = inputs.shape[0]
        y_past = targets[:, :final_model.src_len, :]
        y_target = targets[:, final_model.src_len:final_model.src_len + pred_len, :]

        tgt = torch.zeros((batch_size, final_model.src_len + pred_len, tgt_size), device=device)
        tgt[:, :final_model.src_len, :] = y_past

        for i in range(final_model.src_len, final_model.src_len + pred_len):
            decoder_predict = final_model(inputs, tgt, training=False)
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

print('\n测试结果:')
print('MSE:', mse)
print('NSE:', nse)
print('RMSE:', rmse)
print('MAE:', mae)

current_metrics = {'MSE': mse, 'NSE': nse, 'RMSE': rmse, 'MAE': mae}
metrics_df = pd.concat([metrics_df, pd.DataFrame([current_metrics])], ignore_index=True)

actual_values = actual_values[:, -1]
predicted_values = predicted_values[:, -1]

results = pd.DataFrame({
    'Target': actual_values,
    'Prediction': predicted_values
})

results.to_csv('PSO-predictions.csv', index=False)
print("Results saved to PSO-predictions.csv")

end_time = time.time()
total_time = end_time - start_time
hours, remainder = divmod(total_time, 3600)
minutes, seconds = divmod(remainder, 60)
print(f"\n总运行时间: {int(hours):02d}:{int(minutes):02d}:{seconds:.2f}")

metrics_df_rounded = metrics_df.round(6)
metrics_df_rounded.to_csv('粒子群结果.csv', index=False)
print("评价指标已保存")