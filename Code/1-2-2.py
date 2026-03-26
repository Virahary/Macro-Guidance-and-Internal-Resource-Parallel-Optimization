import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt

# 数据加载
data = {
    "Year": [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023],
    "Passenger Volume": [961000, 983000, 1015000, 1072000, 1072000, 1306000, 0, 117000, 1167000, 1670000],
    "overall revenue": [138692312, 152290557, 141030911, 139462938, 139462938, 147130151, 157795406, 167873708,
                        172424376, 203705216],
    "hotel tax": [1303919, 1378365, 1489743, 1488951, 1488951, 1632106, 1312939, 1240271, 2583590, 3202322],
    "visitor fees": [6175467, 6067877, 6122656, 6335157, 6335157, 7000677, 4916033, 1017529, 3757471, 8494909],
    "tourism taxes": [32071, 33439, 34677, 35603, 35906, 37496, 19077, 37829, 53740, 59158],
    "tourism expenses": [2250268, 2406074, 2447657, 1264728, 609829, 542634, 2228086, 824159, 831606, 803356],
    "water expenses": [5911028, 5697779, 5732274, 5406762, 5390688, 6753275, 5707941, 5897479, 6436400, 6368584],
    "waste management expenses": [999083, 1080016, 1197499, 1118711, 1159613, 1460040, 1621765, 1828312, None, None],
    "carbon emission（百万吨）": [33.8, 34.9, 33.3, 33.6, 34.4, 34.2, 35.9, 39.7, 41.3, None]
}

df = pd.DataFrame(data)

# 使用均值填充缺失值
df.fillna(df.mean(), inplace=True)

# 对数据集进行插值（除了'Year'列）
for feature in df.columns:
    if feature != "Year":
        spline = UnivariateSpline(df["Year"], df[feature], s=0.5)
        df[feature] = spline(df["Year"])

# 选择特征和目标变量
features = ["overall revenue", "hotel tax", "visitor fees", "tourism taxes", "tourism expenses",
            "water expenses", "waste management expenses", "carbon emission（百万吨）"]
target = "Passenger Volume"

# 特征矩阵X和目标变量y
X = df[features].values
y = df[target].values

# 数据标准化
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

# 准备数据进行LSTM训练 - 转换为3D输入格式
X_3d = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))

# 划分训练集
X_train = X_3d
y_train = y_scaled

# 将数据转换为 PyTorch 张量
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

# LSTM模型定义
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]  # 取最后一个时间步的输出
        output = self.fc(lstm_out)
        return output

# 超参数
input_size = X_train.shape[2]
hidden_size = 50
output_size = 1
epochs = 100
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

    # 反向传播和优化
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')

# 评估模型
model.eval()
with torch.no_grad():
    y_pred_train = model(X_train_tensor)

# 逆转标准化
y_pred_rescaled = scaler_y.inverse_transform(y_pred_train.numpy())

# 绘制训练过程损失值变化
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, label="Training Loss", color="green")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.show()

# 绘制预测结果与实际值对比图
plt.figure(figsize=(10, 6))
years = df["Year"]
plt.plot(years, y_rescaled, label="Actual Passenger Volume", color="blue")
plt.plot(years, y_pred_rescaled, label="Predicted Passenger Volume", color="orange")

# 为2024年添加预测点
future_year = 2024
X_future = np.array([[df["overall revenue"].mean(), df["hotel tax"].mean(), df["visitor fees"].mean(),
                       df["tourism taxes"].mean(), df["tourism expenses"].mean(), df["water expenses"].mean(),
                       df["waste management expenses"].mean(), df["carbon emission（百万吨）"].mean()]])  # 填充未来年份的特征
X_future_scaled = scaler_X.transform(X_future)
X_future_3d = X_future_scaled.reshape((X_future_scaled.shape[0], 1, X_future_scaled.shape[1]))
X_future_tensor = torch.tensor(X_future_3d, dtype=torch.float32)

# 使用模型进行预测
model.eval()
with torch.no_grad():
    y_pred_2024_scaled = model(X_future_tensor).numpy()

# 逆转标准化
y_pred_2024_rescaled = scaler_y.inverse_transform(y_pred_2024_scaled)

# 在图中添加2024的预测点
plt.scatter(future_year, y_pred_2024_rescaled[0], color="green", label="2024 Predicted Value", zorder=5)

# 为2024年预测结果添加到预测曲线
plt.plot([years.iloc[-1], future_year], [y_rescaled[-1], y_pred_2024_rescaled[0]], color="red", linestyle="--")

plt.xlabel("Year")
plt.ylabel("Passenger Volume")
plt.title("Actual vs Predicted Passenger Volume")
plt.legend()
plt.grid(True)
plt.show()
