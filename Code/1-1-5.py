import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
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

df['carbon emission（百万吨）'] = 35.82834045

# 2. 数据预处理
features = ['population', 'overall revenue', 'hotel tax', 'visitor fees', 'tourism taxes',
            'tourism expenses', 'water expenses', 'waste management expenses', 'carbon emission（百万吨）']
target = 'Passenger Volume'

X = df[features].values
y = df[target].values

# 数据标准化
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_y = MinMaxScaler(feature_range=(0, 1))

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

def create_sequences(X, y, time_steps=1):
    X_seq, y_seq = [], []
    for i in range(len(X) - time_steps):
        X_seq.append(X[i:i + time_steps])
        y_seq.append(y[i + time_steps])
    return np.array(X_seq), np.array(y_seq)

time_steps = 1
X_seq, y_seq = create_sequences(X_scaled, y_scaled, time_steps)

X_train_tensor = torch.tensor(X_seq, dtype=torch.float32)
y_train_tensor = torch.tensor(y_seq, dtype=torch.float32)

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

input_size = X_train_tensor.shape[2]
hidden_size = 50
output_size = 1
epochs = 300
learning_rate = 0.001

model = LSTMModel(input_size=input_size, hidden_size=hidden_size, output_size=output_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练模型
train_losses = []
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    y_pred = model(X_train_tensor)
    loss = criterion(y_pred, y_train_tensor)
    train_losses.append(loss.item())
    loss.backward()
    optimizer.step()

# 计算训练集上的预测值
train_predictions = model(X_train_tensor).detach().numpy()
train_actuals = y_train_tensor.numpy()

# 反标准化预测值和实际值
train_predictions_rescaled = scaler_y.inverse_transform(train_predictions).flatten()
train_actuals_rescaled = scaler_y.inverse_transform(train_actuals).flatten()

# 计算均方误差
mse_train = mean_squared_error(train_actuals_rescaled, train_predictions_rescaled)
print(f"Training Set Mean Squared Error (MSE): {mse_train}")

# 预测未来值并计算均方误差
future_years = [2023.5, 2024]
last_5_steps = X_scaled[-time_steps:]
all_years = list(df['Year'][time_steps:])
all_predictions = scaler_y.inverse_transform(model(X_train_tensor).detach().numpy()).flatten().tolist()

future_results = []  # 存储预测结果
for future_year in future_years:
    X_future_scaled = last_5_steps.reshape((1, time_steps, last_5_steps.shape[1]))
    X_future_tensor = torch.tensor(X_future_scaled, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        y_pred_future_scaled = model(X_future_tensor).numpy()

    y_pred_future_rescaled = scaler_y.inverse_transform(y_pred_future_scaled)[0, 0]
    all_years.append(future_year)
    all_predictions.append(y_pred_future_rescaled)
    future_results.append({'Year': future_year, 'Predicted Passenger Volume': y_pred_future_rescaled})

    # 更新 last_5_steps
    last_5_steps = np.roll(last_5_steps, -1, axis=0)
    last_5_steps[-1] = X_future_scaled[0, -1]
    last_5_steps[-1, -1] = y_pred_future_scaled[0][0]

# 计算预测结果的均方误差
predicted_actuals = scaler_y.inverse_transform(y_train_tensor.numpy()).flatten()
predicted_mse = mean_squared_error(predicted_actuals, all_predictions[:len(predicted_actuals)])
print(f"Prediction Mean Squared Error (MSE): {predicted_mse}")

# 绘制实际值和预测值曲线
plt.figure(figsize=(10, 5))
plt.plot(all_years, all_predictions, label="Predicted Passenger Volume", color="red", linestyle="--")
plt.plot(df['Year'][time_steps:], scaler_y.inverse_transform(y_train_tensor.numpy()), label="Actual Passenger Volume", color="blue")
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(1))
plt.gca().xaxis.set_minor_locator(ticker.MultipleLocator(0.5))
plt.xticks(rotation=45)
plt.gca().ticklabel_format(useOffset=False, style='plain')  # 禁用科学计数法
plt.xlabel("Year")
plt.ylabel("Passenger Volume")
plt.title("Actual vs Predicted Passenger Volume")
plt.legend()
plt.grid(True)
plt.show()

# 输出预测曲线点数值
curve_results = pd.DataFrame({
    'Year': all_years,
    'Predicted Passenger Volume': all_predictions
})
print("Predicted Curve Values:")
print(curve_results)
