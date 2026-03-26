import itertools
import pandas as pd

# 输入参数
T_t = 1670000
S_t = 203705216
Tax_t = 59158
C_t = 803356
A_t = 121.9791713
w1, w2, w3 = 0.1, 0.3, 0.6
T_max = T_t*0.4  # 用户提供的 T_max（当 q3=0 时）

# 新增约束的系数
alpha = 2  # 成本与游客数量的线性系数
beta = 160671  # 固定成本
gamma1, gamma2 = 0.4, 0.6  # 税收分配比例
mu1, mu2 = 0.5, 1  # 社会与环境负面影响系数

# 遍历所有政策组合（q1, q2, q3, q4）
results = []
for q1, q2, q3, q4 in itertools.product([0, 1], repeat=4):
    # --- 步骤 1: 确定游客数量 T_{t+1} ---
    if q3 == 1:
        T_next = 0.5 * T_t  # 当 q3=1 时，T_max = 0.5*T_t = 835,000
    else:
        T_next = T_max  # 当 q3=0 时，使用用户提供的 T_max = 1,336,000

    # --- 步骤 2: 计算收入 S_{t+1} ---
    policy_effect = (q2 * 0.05 - q4 * 0.01) + 1  # 政策对收入的影响
    S_next = T_next * A_t * policy_effect

    # --- 步骤 3: 计算额外税收 T_ax_{t+1} ---
    Tax_next = S_next * q1 * 0.03  # 仅当 q1=1 时征收

    # --- 步骤 4: 计算成本 C_{t+1} ---
    C_next = alpha * T_next + beta

    # --- 约束检查 1: 成本是否超过收入？---
    if C_next > S_next:
        continue  # 跳过不满足约束的组合

    # --- 步骤 5: 计算社会与环境层面的分配 S1, S2 ---
    S1 = gamma1 * Tax_next - mu1 * T_next
    S2 = gamma2 * Tax_next - mu2 * T_next

    # --- 约束检查 2: S1 和 S2 是否非负？---
    if S1 < 0 or S2 < 0:
        continue  # 跳过不满足约束的组合

    # --- 约束检查 3: 税收是否覆盖社会与环境成本？---
    required_tax = (mu1 + mu2) * T_next
    if Tax_next < required_tax:
        continue  # 跳过不满足约束的组合

    # --- 步骤 6: 计算目标函数 f ---
    W = S_next - C_next
    f = (w1 * S1) + (w2 * W) + (w3 * S2)

    # 记录结果
    results.append({
        "q1": q1, "q2": q2, "q3": q3, "q4": q4,
        "T_next": T_next,
        "S_next": S_next,
        "Tax_next": Tax_next,
        "C_next": C_next,
        "S1": S1,
        "S2": S2,
        "W": W,
        "f": f
    })

# 转换为 DataFrame 并找到最优解
df = pd.DataFrame(results)
if not df.empty:
    best_policy = df.loc[df['f'].idxmax()]
    print("最优政策组合:")
    print(f"q1={best_policy['q1']}, q2={best_policy['q2']}, q3={best_policy['q3']}, q4={best_policy['q4']}")
    print(f"目标函数值 f = {best_policy['f']:.2f}")
else:
    print("没有满足所有约束的政策组合。")

# 输出所有可行组合的详细结果
print("\n所有可行组合的详细结果:")
print(df.round(2))