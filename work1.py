import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import re

# 生成合成数据：y = sin(x)
x = np.linspace(-np.pi, np.pi, 10000)  # 输入从 -π 到 π
y = np.sin(x)  # 目标输出

# 转换为PyTorch张量
x_tensor = torch.from_numpy(x).float().unsqueeze(1)  # 形状：(10000, 1)
y_tensor = torch.from_numpy(y).float().unsqueeze(1)

# 定义简单MLP网络
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(1, 10)  # 输入层到隐藏层（10个神经元）
        self.fc2 = nn.Linear(10, 1)  # 隐藏层到输出层
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))  # ReLU激活函数
        x = self.fc2(x)
        return x

# 初始化网络、损失函数和优化器
net = SimpleNet()
criterion = nn.MSELoss()  # 均方误差损失
optimizer = optim.Adam(net.parameters(), lr=0.01)  # Adam优化器

# 训练网络（BP过程）
epochs = 10000
loss_history = []
for epoch in range(epochs):
    optimizer.zero_grad()  # 清零梯度
    output = net(x_tensor)  # 前向传播
    loss = criterion(output, y_tensor)  # 计算损失
    loss.backward()  # 反向传播，计算梯度
    optimizer.step()  # 更新权重

    loss_history.append(loss.item())
    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.6f}')

# 绘制并保存损失曲线
plt.figure(figsize=(6, 4))
plt.plot(loss_history, label='Train MSE Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()

# ...existing code...
# 预测（训练集）
# with torch.no_grad():
#     predicted = net(x_tensor).detach().numpy()

# 随机生成1000个测试用例并验证“准确率”:
# acc = 1 - |pred-true| / (|true| + eps)，并将结果裁剪到[0,1]
# with torch.no_grad():
#     net.eval()
#     x_test = (torch.rand(1000, 1) * (2 * np.pi) - np.pi).float()  # 均匀采样[-pi, pi]
#     y_true = torch.sin(x_test)
#     y_pred = net(x_test)

#     eps = 1e-8  # 避免除零
#     acc = 1.0 - torch.abs(y_pred - y_true) / (torch.abs(y_true) + eps)
#     acc = torch.clamp(acc, 0.0, 1.0)

#     mean_acc = acc.mean().item()
#     median_acc = acc.median().item()
#     min_acc = acc.min().item()
#     frac_ge_90pct = (acc >= 0.9).float().mean().item() * 100.0

#     print(f'- 准确率: {mean_acc:.6f}')
# 预测（训练集）
with torch.no_grad():
    predicted = net(x_tensor).detach().numpy()

# 将预测时数值改为手动输入
with torch.no_grad():
    net.eval()
    while True:
        user = input("请输入待预测的 x 值（以空格或逗号分隔），输入 q 退出：").strip()
        if user.lower() in ("q", "quit", "exit"):
            break
        if not user:
            continue
        try:
            parts = [p for p in re.split(r"[,\s]+", user) if p]
            xs = [float(p) for p in parts]
        except ValueError:
            print("输入包含非数字，请重试。")
            continue

        x_test = torch.tensor(xs, dtype=torch.float32).unsqueeze(1)
        y_true = torch.sin(x_test)
        y_pred = net(x_test)

        # ...existing code...
        eps = 1e-8
        acc = 1.0 - torch.abs(y_pred - y_true) / (torch.abs(y_true) + eps)
        acc = torch.clamp(acc, 0.0, 1.0)

        # 展平为一维列表，避免单值变成 float
        yt_list = y_true.view(-1).tolist()
        yp_list = y_pred.view(-1).tolist()
        acc_list = acc.view(-1).tolist()

        for xi, yt, yp, ai in zip(xs, yt_list, yp_list, acc_list):
            print(f"x={xi:.6f}, sin(x)={yt:.6f}, pred={yp:.6f}, 准确率={ai:.4f}")

        mean_acc = acc.mean().item()
        median_acc = acc.median().item()
        min_acc = acc.min().item()
        frac_ge_90pct = (acc >= 0.9).float().mean().item() * 100.0
        print(f"- 平均准确率: {mean_acc:.6f}")
# ...existing code...