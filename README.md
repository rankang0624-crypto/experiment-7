# 计算机视觉实验 7：ResNet 残差网络与迁移学习实验报告


## 一、实验目的

1. 理解 ResNet 残差网络的基本结构与残差学习思想，掌握 `BasicBlock`、恒等映射和降维投影的作用。
2. 掌握使用 PyTorch 和 TorchVision 构建、改造和查看 ResNet-18 模型的方法。
3. 掌握图像分类任务中数据集加载、预处理、子集划分、训练、测试和指标统计的完整流程。
4. 理解迁移学习的基本原理，通过对比 ImageNet 预训练权重与随机初始化权重，分析预训练特征对收敛速度和分类性能的影响。
5. 学会使用损失曲线、准确率曲线和混淆矩阵分析模型训练过程及易混淆类别。

## 二、实验环境与实验数据

### 2.1 实验环境

| 项目 | 本次实际运行配置 |
| --- | --- |
| 开发工具 | PyCharm 2025.2.2 |
| Python | 3.12.16 |
| PyTorch | 2.14.1+cu126 |
| TorchVision | 0.29.1+cu126 |
| 计算设备 | NVIDIA GeForce RTX 4060 Laptop GPU（CUDA） |
| 批次大小 | 16 |
| 训练轮数 | 10 Epoch |
| 随机种子 | 42 |
| 可视化工具 | Matplotlib、Seaborn、scikit-learn |

### 2.2 数据集说明

参考文档的说明文字中混用了“MNIST”和“Inception-v3”等名称，但文档中的实际可执行代码使用的是 **FashionMNIST** 数据集和 **ResNet-18** 模型，因此本实验以代码为准。

FashionMNIST 包含 10 类服饰灰度图像，原始尺寸为 `1×28×28`。为了匹配 ImageNet 预训练模型的输入形式，实验采用如下预处理：

1. 将图像缩放为 `224×224`；
2. 将单通道灰度图扩展为 3 通道；
3. 转换为 PyTorch 张量。

主实验按文档设置 `n=5`，使用固定随机种子抽取 20% 的数据，实际得到训练集 12000 张、测试集 2000 张。迁移学习对比实验按文档设置 `n=10`，得到训练集 6000 张、测试集 1000 张。

## 三、实验原理与模型结构分析

ResNet 的核心是残差连接。对于输入特征 $x$，残差块学习残差映射 $F(x)$，最终输出为：

$$
y = F(x) + x
$$

当输入与输出通道数或特征图尺寸不一致时，通过 `1×1` 卷积完成投影匹配；当二者一致时，直接使用恒等映射。残差连接使梯度能够沿捷径路径传播，从而缓解深层网络中的梯度消失和网络退化问题。

ResNet-18 的主要结构为：

1. 初始卷积层：`7×7` 卷积，64 个输出通道，输出尺寸为 `64×112×112`；
2. 最大池化层：输出尺寸为 `64×56×56`；
3. 四个残差阶段：每个阶段包含 2 个 `BasicBlock`，共 8 个残差块，通道数依次为 `64、128、256、512`；
4. 全局平均池化层：将特征压缩为 `512×1×1`；
5. 全连接分类层：将原来的 1000 类输出修改为 10 类，即 `Linear(512, 10)`。

模型总参数量为 **11,181,642**，全部参数均可训练。其中最后的分类层参数量为 5130，而原始 ImageNet 版本的 1000 类分类层参数量为 513000。

## 四、实验过程

### 4.1 导入依赖库

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
```

### 4.2 设置超参数与计算设备

```python
batch_size = 16
epochs = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

本机成功检测到 CUDA，因此模型训练和测试均在 RTX 4060 GPU 上完成。

### 4.3 数据预处理与子集划分

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_full = datasets.FashionMNIST(
    root="data", train=True, download=False, transform=transform
)
test_full = datasets.FashionMNIST(
    root="data", train=False, download=False, transform=transform
)

n = 5
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False
)
```

迁移学习对比实验中仅将抽样参数改为 `n=10`，其余数据读取和预处理方式相同。

### 4.4 构建并改造 ResNet-18 模型

模型构建代码如下：

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)

summary(model, input_size=(3, 224, 224))
```

**对应真实结果截图：** 在 PyCharm 中实际运行模型结构摘要和结果处理程序后的截图，终端显示 ResNet-18 各层输出尺寸、参数量及程序正常退出。

<img width="1536" height="864" alt="image" src="https://github.com/user-attachments/assets/d4a9dbd3-1f7e-4979-a75c-d1b7908c65de" />


主实验使用 ImageNet 预训练权重，并采用较小的学习率 `1e-5` 对整个模型进行微调。为验证迁移学习效果，对比实验分别训练：

- 无预训练权重：`weights=None`，Adam 学习率为 `1e-3`；
- 有预训练权重：`weights=DEFAULT`，Adam 学习率为 `1e-4`。

### 4.5 模型训练

训练阶段的流程为：切换 `model.train()` 模式、将数据移动到 GPU、梯度清零、前向传播、计算交叉熵损失、反向传播和更新参数。

```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
```

**对应真实结果截图：** 主实验前 5 个 Epoch 的真实训练结果，显示实际设备为 RTX 4060 Laptop GPU，训练集为 12000 张，测试集为 2000 张，并逐轮打印测试损失与准确率。

<img width="1536" height="864" alt="image" src="https://github.com/user-attachments/assets/5d1744c9-567e-46c4-b175-bb4fea8e3a2d" />

### 4.6 模型测试

测试阶段使用 `model.eval()` 和 `torch.no_grad()`，关闭 BatchNorm、Dropout 的训练行为并停止梯度计算，同时累计正确预测数、测试损失和每个样本的预测标签。

```python
model.eval()
correct = 0
total_loss = 0.0
all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += F.cross_entropy(out, y).item()
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

acc = correct / len(test_dataset)
avg_loss = total_loss / len(test_loader)
print(f"Loss: {avg_loss:.4f}  Acc: {acc:.4f}")
```

**对应真实结果截图：** 下图是测试循环实际输出到 PyCharm 控制台的日志，包含各 Epoch 的测试损失、测试准确率以及程序退出代码。表中预训练对照组最后一个 Epoch 的测试结果为 `Loss=0.2983, Acc=0.9180`。

<img width="1536" height="864" alt="image" src="https://github.com/user-attachments/assets/cd626b06-dc22-4f55-b247-db84070913de" />


### 4.7 绘制损失与准确率曲线

将每个 Epoch 的测试损失和准确率保存到列表中，训练结束后绘制双曲线：

```python
epochs = list(range(1, len(losses) + 1))
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, losses, marker="o")
plt.title("Test Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(epochs, accs, marker="o")
plt.title("Test Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("resnet18_loss_acc.png")
plt.show()
```

**对应真实结果截图：** 使用本次主实验 10 个 Epoch 的真实指标生成，最终测试损失为 0.2639，最终测试准确率为 93.00%。

<img width="1800" height="720" alt="image" src="https://github.com/user-attachments/assets/e43c0d70-7be6-4ff3-ad5c-8b72669dce47" />


### 4.8 绘制混淆矩阵

使用测试阶段保存的真实标签 `all_labels` 和预测标签 `all_preds` 绘制混淆矩阵：

```python
class_names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("resnet18_confusion_matrix.png")
plt.show()
```

**对应真实结果截图：** 使用本次主实验 2000 张测试图像的真实预测结果生成，对角线正确分类样本为 1860 张，总体准确率为 93.00%。

<img width="1440" height="1080" alt="image" src="https://github.com/user-attachments/assets/9bef04aa-1e2b-45fd-9a53-a7404db0a1ae" />

### 4.9 迁移学习对比与曲线绘制

迁移学习对比实验使用相同的数据子集和预处理方式，分别训练随机初始化模型和 ImageNet 预训练模型。核心代码与绘图代码如下：

```python
def make_model(use_pretrained):
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)

# 随机初始化：从零开始学习，采用较大学习率
model_no_pretrain = make_model(use_pretrained=False)
optimizer_no_pretrain = optim.Adam(model_no_pretrain.parameters(), lr=1e-3)

# ImageNet 预训练：微调预训练特征，采用较小学习率保护已有特征
model_pretrain = make_model(use_pretrained=True)
optimizer_pretrain = optim.Adam(model_pretrain.parameters(), lr=1e-4)

epochs = list(range(1, epochs_count + 1))
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, losses_pretrain, "-o", color="red",
         label="With Pretrained Weights")
plt.plot(epochs, losses_no_pretrain, "-s", color="green",
         label="Without Pretrained Weights")
plt.title("Test Loss Curve Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, accs_pretrain, "-o", color="red",
         label="With Pretrained Weights")
plt.plot(epochs, accs_no_pretrain, "-s", color="green",
         label="Without Pretrained Weights")
plt.title("Test Accuracy Curve Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig("resnet18_loss_acc_comparison.png")
plt.show()
```

**对应真实结果截图：** 使用本次 10% 数据实验的真实指标生成。随机初始化模型最终准确率为 87.80%，ImageNet 预训练模型最终准确率为 91.80%。

<img width="2520" height="900" alt="image" src="https://github.com/user-attachments/assets/360fde8b-9351-4320-af57-fe8a201327cb" />

## 五、实验结果与分析

完整文本日志见 [`logs/real_training_log.txt`](./real_training_log.txt)，逐轮指标和 2000 个测试样本的真实预测结果见 [`logs/metrics.json`](./metrics.json)。

### 5.1 主实验结果

主实验共训练 10 个 Epoch，总耗时约 345.8 秒，实际测试结果如下：

| Epoch | 测试损失 | 测试准确率 |
| ---: | ---: | ---: |
| 1 | 0.3741 | 0.8750 |
| 2 | 0.2936 | 0.8955 |
| 3 | 0.2581 | 0.9100 |
| 4 | 0.2479 | 0.9155 |
| 5 | 0.2451 | 0.9175 |
| 6 | 0.2517 | 0.9155 |
| 7 | 0.2470 | 0.9220 |
| 8 | 0.2488 | 0.9255 |
| 9 | 0.2574 | 0.9280 |
| 10 | 0.2639 | **0.9300** |

主实验最终测试损失为 **0.2639**，最终测试准确率为 **93.00%**，最高准确率出现在第 10 个 Epoch。

从曲线可以看到：

1. 第 1 至第 3 个 Epoch 损失快速由 0.3741 下降到 0.2581，准确率由 87.50% 提升到 91.00%，说明预训练特征能够很快适应 FashionMNIST 任务。
2. 第 4 个 Epoch 后损失进入约 `0.245～0.264` 的波动区间，准确率总体仍继续上升，至第 10 轮达到 93.00%。
3. 后几轮损失略有回升但准确率继续提高，说明交叉熵损失对预测置信度更敏感，而分类准确率关注最大概率对应的类别；在测试子集较小且网络持续微调的情况下，这种波动属于正常现象。

### 5.2 混淆矩阵分析

主实验在 2000 张测试样本上的真实混淆矩阵如下，行表示真实标签，列表示预测标签。

| 真实 \ 预测 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0 T-shirt/top** | **177** | 0 | 3 | 1 | 0 | 0 | 10 | 0 | 0 | 0 |
| **1 Trouser** | 0 | **200** | 1 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| **2 Pullover** | 6 | 0 | **201** | 1 | 6 | 0 | 7 | 0 | 0 | 0 |
| **3 Dress** | 0 | 0 | 3 | **167** | 4 | 0 | 7 | 0 | 0 | 0 |
| **4 Coat** | 0 | 0 | 8 | 2 | **170** | 0 | 11 | 0 | 0 | 0 |
| **5 Sandal** | 0 | 0 | 0 | 0 | 0 | **202** | 0 | 4 | 0 | 0 |
| **6 Shirt** | 26 | 1 | 7 | 7 | 7 | 0 | **163** | 0 | 1 | 0 |
| **7 Sneaker** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **202** | 0 | 3 |
| **8 Bag** | 0 | 0 | 0 | 1 | 1 | 2 | 0 | 0 | **194** | 0 |
| **9 Ankle boot** | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 4 | 0 | **184** |

对角线正确分类样本数为 **1860/2000 = 93.00%**。分析如下：

1. 裤子、凉鞋、运动鞋和包的分类效果最好，类别准确率均在 98% 左右。
2. 衬衫（Shirt，类别 6）是最易混淆的类别，212 张衬衫中有 26 张被误分为 T 恤，7 张被误分为套头衫，7 张被误分为连衣裙，7 张被误分为外套，准确率为 76.89%。
3. 套头衫、外套、T 恤和衬衫同属上装，轮廓和纹理较为相似；在输入图像仅为 28×28 原始信息并上采样到 224×224 的条件下，细粒度差异有限，因此更容易发生跨类别误判。
4. 鞋类之间存在少量混淆，例如运动鞋与短靴之间相互误判，但数量很少。

### 5.3 预训练与随机初始化对比

在 10% 数据（6000 张训练、1000 张测试）条件下，对两种初始化方式分别训练 10 个 Epoch，真实结果如下：

| Epoch | 随机初始化损失 | 随机初始化准确率 | ImageNet 预训练损失 | ImageNet 预训练准确率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6050 | 0.7560 | 0.3370 | **0.8670** |
| 2 | 0.5322 | 0.7860 | 0.3251 | **0.8810** |
| 3 | 0.4715 | 0.8120 | 0.2541 | **0.9160** |
| 4 | 0.4023 | 0.8600 | 0.3012 | **0.9000** |
| 5 | 0.4219 | 0.8530 | 0.3017 | **0.9050** |
| 6 | 0.3582 | 0.8660 | 0.2967 | **0.9100** |
| 7 | 0.5703 | 0.8050 | 0.3620 | **0.9050** |
| 8 | 0.4891 | 0.8260 | 0.3038 | **0.9150** |
| 9 | 0.3454 | 0.8780 | 0.4284 | **0.8790** |
| 10 | 0.3717 | 0.8780 | 0.2983 | **0.9180** |

| 模型 | 最佳准确率 | 最佳 Epoch | 最终损失 | 最终准确率 | 训练耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 随机初始化，Adam `lr=1e-3` | 87.80% | 9 | 0.3717 | 87.80% | 183.9 s |
| ImageNet 预训练，Adam `lr=1e-4` | **91.80%** | 10 | **0.2983** | **91.80%** | 164.1 s |

对比结果表明：

1. 预训练模型第 1 个 Epoch 的准确率就达到 86.70%，比随机初始化模型高 11.10 个百分点，启动收敛速度明显更快。
2. 10 个 Epoch 中，预训练模型每个 Epoch 的准确率都高于随机初始化模型；最终准确率高 4.00 个百分点，最终测试损失降低约 0.0734。
3. 随机初始化模型使用较大的 `1e-3` 学习率，第 7、8 个 Epoch 出现明显波动；预训练模型整体更平稳，但第 9 个 Epoch 也出现一次回落到 87.90%，说明小样本、单次随机划分和高学习率仍会带来波动。
4. 预训练模型使用更小的学习率，是为了避免较大的参数更新破坏 ImageNet 上已经学到的通用边缘、纹理和形状特征；随机初始化模型需要更大学习率加快从零学习。因此实验同时改变了初始化方式和学习率，这是参考代码采用的迁移学习设置，但不能把全部差异严格归因于是否预训练。

## 六、实验小结

### 6.1 实验结论

1. 通过打印网络结构，直观理解了 ResNet-18 由卷积层、批归一化层、ReLU、最大池化、8 个残差块、全局平均池化和全连接层组成。残差连接封装在 `BasicBlock` 内部，使网络在增加深度的同时保持较好的优化能力。
2. ImageNet 预训练权重在 FashionMNIST 小样本任务上表现出明显的正向迁移效果。主实验使用 20% 数据即可达到 93.00% 的测试准确率；在 10% 数据的对照组中，预训练模型也比随机初始化模型高 4.00 个百分点，并在第 1 轮就取得更高准确率。
3. 混淆矩阵表明模型对裤子、鞋、包等轮廓差异较大的类别识别较好，主要误差集中在衬衫、T 恤、套头衫、连衣裙和外套等上装类别之间。
4. 实验加深了对迁移学习流程的理解：更换分类头、加载预训练权重、选择较小微调学习率、冻结或微调参数、监控准确率和损失变化，都是实际迁移学习任务中的关键环节。

### 6.2 心得体会

本次实验不仅验证了参考文档中的 ResNet-18 迁移学习流程，也让我认识到实验结果会受到计算设备、随机划分、学习率、数据预处理和训练轮数的共同影响。实际运行结果与参考文档中的截图并不需要完全一致，但数据变化趋势以及“预训练模型收敛更快、性能更高”的结论一致。

在实验过程中，我进一步熟悉了 PyCharm 中配置 Python 环境、运行实验程序、查看模型结构摘要、保存训练日志和分析可视化结果的方法。同时，通过真实混淆矩阵能够定位模型的主要错误来源，而不是只停留在总体准确率上。

