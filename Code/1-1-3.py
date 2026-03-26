import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import pandas as pd

# 数据准备（保持不变）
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

# 归一化数据
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# 创建时间序列数据集
def create_dataset(data, time_step=1):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:(i + time_step)])
        y.append(data[i + time_step, 1])  # 预测Passenger Volume
    return np.array(X), np.array(y)

# 设置时间步
time_step = 10  # 使用过去10个时间步的数据
X, y = create_dataset(scaled_data, time_step)

# 转换为 PyTorch 张量
X = torch.from_numpy(X).float()
y = torch.from_numpy(y).float().view(-1, 1)

# LSTM模型（保持不变）
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_layer_size, output_size, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)  # 添加dropout防止过拟合
        self.fc = nn.Linear(hidden_layer_size, output_size)

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        out = self.dropout(out)  # 应用dropout
        out = self.fc(out[:, -1, :])  # 使用最后一个时间步的输出
        return out

input_size = X.shape[2]  # 输入特征的数量
hidden_layer_size = 50  # 隐藏层大小
output_size = 1  # 预测Passenger Volume

model = LSTMModel(input_size, hidden_layer_size, output_size)

# 损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # 降低学习率

# 训练模型
epochs = 500
for epoch in range(epochs):
    model.train()
    output = model(X)
    loss = criterion(output, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

# 预测未来的Passenger Volume（预测两个时间步长的数据）
model.eval()
with torch.no_grad():
    last_data = scaled_data[-time_step:].reshape(1, time_step, -1)
    last_data = torch.from_numpy(last_data).float()

    # 第一个预测
    prediction1 = model(last_data)

    # 将第一个预测值作为下一个输入数据，预测第二个时间步
    last_data_with_pred1 = np.copy(last_data.numpy())  # 将数据转换为 numpy 数组
    last_data_with_pred1[0, -1, 1] = prediction1.item()  # 将预测值填入第二列（Passenger Volume）
    prediction2 = model(torch.from_numpy(last_data_with_pred1).float())

# 反归一化预测结果
last_data_with_prediction = np.copy(scaled_data[-1, :])  # 获取最后一行数据
last_data_with_prediction[1] = prediction1.item()  # 将预测值放入 Passenger Volume 的位置
predicted_value1 = scaler.inverse_transform(last_data_with_prediction.reshape(1, -1))

last_data_with_prediction2 = np.copy(last_data_with_pred1[0, -1, :])  # 获取新的数据
last_data_with_prediction2[1] = prediction2.item()  # 填入第二个预测值
predicted_value2 = scaler.inverse_transform(last_data_with_prediction2.reshape(1, -1))

print(f"Predicted Passenger Volume for next step: {predicted_value1[0, 1]}")
print(f"Predicted Passenger Volume for second step: {predicted_value2[0, 1]}")

# 可视化：绘制原数据集与预测的曲线
plt.plot(df['Passenger Volume'], label='True Passenger Volume')
plt.plot(range(len(df), len(df) + 1), predicted_value1[0, 1], label='Predicted Step 1', marker='o')
plt.plot(range(len(df) + 1, len(df) + 2), predicted_value2[0, 1], label='Predicted Step 2', marker='o')
plt.legend()
plt.show()

# 计算均方误差
with torch.no_grad():
    model.eval()
    predicted = model(X)  # 在训练集上进行预测
    mse = criterion(predicted, y)
    print(f'Mean Squared Error (MSE) on training data: {mse.item():.4f}')
