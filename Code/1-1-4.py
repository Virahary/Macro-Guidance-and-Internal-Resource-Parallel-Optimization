import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# 1. 数据加载
data = {
    'population': [32501, 32615.9314, 32644, 32589.3186, 32456, 32265.16921, 32106, 32051.75457, 32044, 32020.8125,
                   32038, 32140.12043, 32209, 32131.70579, 31979, 31845.8064, 31740, 31647.6936, 31555],
    'Passenger Volume': [961000, 976052.9682, 983000, 992447.0318, 1015000, 1052533.905, 1072000, 1054417.35, 1072000,
                         1183921.697, 1306000, 1310687.487, 0, 55350, 117000, 455126.9647, 1167000,
                         1742123.035, 1670000],
    'overall revenue': [138692312, 151550694.2, 152290557, 146815947.1, 141030911, 139254144.2, 139462938, 139056478.8,
                        139462938, 142451966.7, 147130151, 152248078.4, 157795406, 163633777, 167873708, 169459832.4,
                        172424376, 182071462.6, 203705216],
    'hotel tax': [1303919, 1324161.616, 1378365, 1441801.384, 1489743, 1503552.099, 1488951, 1466149.972, 1488951,
                  1583547.388, 1632106, 1522935.6, 1312939, 1132867.336, 1240271, 1813035.805, 2583590, 3172997.445,
                  3202322],
    'visitor fees': [6175467, 6118446.36, 6067877, 6057899.89, 6122656, 6261564.454, 6335157, 6262433.918, 6335157,
                     6756269.247, 7000677, 6459410.592, 4916033, 2585715.384, 1017529, 1601487.122, 3757471,
                     6412828.878, 8494909],
    'tourism taxes': [32071, 32834.21829, 33439, 34011.28171, 34677, 35413.40487, 35603, 35058.22383, 35906,
                      38963.69982, 37496, 26952.72688, 19077, 25089.64267, 37829, 47697.95244, 53740, 57158.79756,
                      59158],
    'tourism expenses': [2250268, 2213322.557, 2406074, 2570269.693, 2447657, 1899449.795, 1264728, 882025.8784, 609829,
                         335584.4419, 542634, 1525569.229, 2228086, 1707207.142, 824159, 592586.5776, 831606,
                         1061701.172, 803356],
    'water expenses': [5911028, 5724474.356, 5697779, 5733019.644, 5732274, 5619573.193, 5406762, 5199474.458, 5390688,
                       6185891.351, 6753275, 6360191.637, 5707941, 5610358.974, 5897479, 6212664.342, 6436400,
                       6508451.408, 6368584],
    'waste management expenses': [999083, 1011408.401, 1080016, 1157761.099, 1197499, 1170127.078, 1118711, 1100787.964,
                                  1159613, 1309094.943, 1460040, 1536894.141, 1621765, 1777008.494, 1828312,
                                  1620064.491, 1308129.875, 1126240.79, 1308129.875],
    'carbon emission（百万吨）': [33.8, 35.06924334, 34.9, 34.05575666, 33.3, 33.20773002, 33.6, 34.11332327, 34.4,
                                34.27647692, 34.2, 34.69326906, 35.9, 37.75044682, 39.7, 41.09244364, 41.3, 39.70200086,
                                35.677778]
}

df = pd.DataFrame(data)

# 添加年份列（从2014年开始，步长为0.5）
df['Year'] = [2014 + i * 0.5 for i in range(len(df))]

# 2. 数据预处理
features = ['population', 'overall revenue', 'hotel tax', 'visitor fees', 'tourism taxes',
            'tourism expenses', 'water expenses', 'waste management expenses', 'carbon emission（百万吨）']
target = 'Passenger Volume'

# 选择特征矩阵 X 和目标变量 y
X = df[features].values
y = df[target].values

# 数据标准化
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

# 转换为 3D 输入格式
X_3d = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# 转换为 PyTorch 张量
X_train_tensor = torch.tensor(X_3d, dtype=torch.float32)
y_train_tensor = torch.tensor(y_scaled, dtype=torch.float32)

# 3. 构建 LSTM 模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        output = self.fc(lstm_out)
        return output

# 超参数
input_size = X_train_tensor.shape[2]
hidden_size = 50
output_size = 1
epochs = 200
learning_rate = 0.001

# 初始化模型、损失函数和优化器
model = LSTMModel(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练模型
train_losses = []
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    # 前向传播
    y_pred = model(X_train_tensor)

    # 计算损失
    loss = criterion(y_pred, y_train_tensor)
    train_losses.append(loss.item())

    # 反向传播和优化
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 评估模型
model.eval()
with torch.no_grad():
    y_pred_train = model(X_train_tensor)

# 逆转标准化
y_pred_rescaled = scaler_y.inverse_transform(y_pred_train.numpy())
y_train_rescaled = scaler_y.inverse_transform(y_train_tensor.numpy())

# 绘制实际值和预测值对比
plt.figure(figsize=(10, 5))
plt.plot(df['Year'], y_train_rescaled, label="Actual Passenger Volume", color="blue", marker="o")
plt.plot(df['Year'], y_pred_rescaled, label="Predicted Passenger Volume", color="red", linestyle="--", marker="x")

# 为2024年添加预测点
future_year = 2024
X_future = np.array([[df["population"].mean(), df["overall revenue"].mean(), df["hotel tax"].mean(),
                      df["visitor fees"].mean(), df["tourism taxes"].mean(), df["tourism expenses"].mean(),
                      df["water expenses"].mean(), df["waste management expenses"].mean(),
                      df["carbon emission（百万吨）"].mean()]])  # 使用均值作为预测输入
X_future_scaled = scaler_X.transform(X_future)
X_future_3d = X_future_scaled.reshape((X_future_scaled.shape[0], 1, X_future_scaled.shape[1]))
X_future_tensor = torch.tensor(X_future_3d, dtype=torch.float32)

model.eval()
with torch.no_grad():
    y_pred_2024_scaled = model(X_future_tensor).numpy()

y_pred_2024_rescaled = scaler_y.inverse_transform(y_pred_2024_scaled)

# 在图中添加2024预测点
plt.scatter(future_year, y_pred_2024_rescaled[0], color="green", label="2024 Predicted Value", zorder=5)
plt.plot([df['Year'].iloc[-1], future_year], [y_pred_rescaled[-1], y_pred_2024_rescaled[0]], color="red", linestyle="--")

# 设置 x 轴显示整数年份
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(1))
plt.gca().xaxis.set_minor_locator(ticker.MultipleLocator(0.5))
plt.xticks(rotation=45)

plt.xlabel("Year")
plt.ylabel("Passenger Volume")
plt.title("Actual vs Predicted Passenger Volume")
plt.legend()
plt.grid(True)
plt.show()

# 绘制损失值曲线
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, label="Training Loss", color="green")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.show()
