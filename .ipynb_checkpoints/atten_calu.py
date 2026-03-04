# import numpy as np


import matplotlib

matplotlib.use('TkAgg')  # 或者 'Qt5Agg'，都行
#
import numpy as np
import matplotlib.pyplot as plt
#
# # 数据集与准确率
# datasets = ["Caltech7", "Handwritten", "Dermatology", "Forest", "EEG"]
# accuracy = np.array([
#     [0.9211, 0.9784, 0.9580, 0.8556, 0.6050],  # MDA-Basic
#     [0.9208, 0.9768, 0.9694, 0.8551, 0.6750],  # w/o Attn (仅形变)
#     [0.9356, 0.9862, 0.9794, 0.8642, 0.6650],  # w/o DA (仅注意力)
#     [0.9438, 0.9864, 0.9858, 0.8857, 0.6975],  # Full Model
# ])
#
# # 基础数据
# base = accuracy[0, :]
# deform = accuracy[1, :] - base  # 形变贡献
# attn = accuracy[2, :] - base    # 注意力贡献
# combined = accuracy[3, :] - base  # 两者结合提升
#
# x = np.arange(len(datasets))
# width = 0.2
#
# # 配色
# colors = {
#     "base": "#A0A0A0",
#     "deform": "#6BAED6",
#     "attn": "#FD8D3C",
#     "combined": "#74C476"
# }
#
# # 绘图
# plt.rcParams.update({
#     "font.size": 11,
#     "font.family": "serif",
#     "axes.titlesize": 12,
#     "axes.labelsize": 11,
#     "legend.fontsize": 9
# })
#
# fig, ax = plt.subplots(figsize=(12,5))
#
# # 各模型柱子
# ax.bar(x - 1.5*width, base, width, label='MDA-Basic', color=colors["base"])
# ax.bar(x - 0.5*width, base, width, color=colors["base"])
# ax.bar(x - 0.5*width, deform, width, bottom=base, label='Deformable GMF', color=colors["deform"])
# ax.bar(x + 0.5*width, base, width, color=colors["base"])
# ax.bar(x + 0.5*width, attn, width, bottom=base, label='Attention', color=colors["attn"])
# ax.bar(x + 1.5*width, base, width, color=colors["base"])
# ax.bar(x + 1.5*width, combined, width, bottom=base, label='Deformable + Attention', color=colors["combined"])
#
# # 坐标轴设置
# ax.set_ylabel('Accuracy')
# ax.set_ylim(0.55, 1.05)
# ax.set_xticks(x)
# ax.set_xticklabels(datasets)
# ax.set_title('Ablation Study on MDA-TSK-FS')
#
# # 在柱顶标注准确率
# for i in range(len(datasets)):
#     ax.text(x[i]-1.5*width, base[i]+0.005, f'{base[i]*100:.1f}%', ha='center', va='bottom', fontsize=8)
#     ax.text(x[i]-0.5*width, accuracy[1,i]+0.005, f'{accuracy[1,i]*100:.1f}%', ha='center', va='bottom', fontsize=8)
#     ax.text(x[i]+0.5*width, accuracy[2,i]+0.005, f'{accuracy[2,i]*100:.1f}%', ha='center', va='bottom', fontsize=8)
#     ax.text(x[i]+1.5*width, accuracy[3,i]+0.005, f'{accuracy[3,i]*100:.1f}%', ha='center', va='bottom', fontsize=8)
#
# # 图例放底部
# ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
#
# plt.tight_layout()
# plt.show()

import torch

forest_dict = torch.load("mul_forest_type_model.pth")
EEG_dict = torch.load("EEG_model.pth")
Caltech7_dict = torch.load("Caltech7_model.pth")
Handwritten_dict = torch.load("Handwritten_model.pth")
Dermatology_dict = torch.load("mul_Dermatology_model.pth")

Dermatology_centers = []
Dermatology_sigmas = []
Dermatology_offsets = []
for key in Dermatology_dict.keys():
    if "center" in key:
        Dermatology_centers.append(Dermatology_dict[key])
    elif "sigma" in key:
        Dermatology_sigmas.append(Dermatology_dict[key])
    elif "offset" in key:
        Dermatology_offsets.append(Dermatology_dict[key])
Dermatology_centers_all = torch.cat([c.flatten() for c in Dermatology_centers])
Dermatology_sigmas_all = torch.cat([s.flatten() for s in Dermatology_sigmas])
Dermatology_offsets_all = torch.cat([o.flatten() for o in Dermatology_offsets])

Handwritten_centers = []
Handwritten_sigmas = []
Handwritten_offsets = []
for key in Handwritten_dict.keys():
    if "center" in key:
        Handwritten_centers.append(Handwritten_dict[key])
    elif "sigma" in key:
        Handwritten_sigmas.append(Handwritten_dict[key])
    elif "offset" in key:
        Handwritten_offsets.append(Handwritten_dict[key])
Handwritten_centers_all = torch.cat([c.flatten() for c in Handwritten_centers])
Handwritten_sigmas_all = torch.cat([s.flatten() for s in Handwritten_sigmas])
Handwritten_offsets_all = torch.cat([o.flatten() for o in Handwritten_offsets])

Caltech7_centers = []
Caltech7_sigmas = []
Caltech7_offsets = []
for key in Caltech7_dict.keys():
    if "center" in key:
        Caltech7_centers.append(Caltech7_dict[key])
    elif "sigma" in key:
        Caltech7_sigmas.append(Caltech7_dict[key])
    elif "offset" in key:
        Caltech7_offsets.append(Caltech7_dict[key])
Caltech7_centers_all = torch.cat([c.flatten() for c in Caltech7_centers])
Caltech7_sigmas_all = torch.cat([s.flatten() for s in Caltech7_sigmas])
Caltech7_offsets_all = torch.cat([o.flatten() for o in Caltech7_offsets])

EEG_centers = []
EEG_sigmas = []
EEG_offsets = []
for key in EEG_dict.keys():
    if "center" in key:
        EEG_centers.append(EEG_dict[key])
    elif "sigma" in key:
        EEG_sigmas.append(EEG_dict[key])
    elif "offset" in key:
        EEG_offsets.append(EEG_dict[key])
EEG_centers_all = torch.cat([c.flatten() for c in EEG_centers])
EEG_sigmas_all = torch.cat([s.flatten() for s in EEG_sigmas])
EEG_offsets_all = torch.cat([o.flatten() for o in EEG_offsets])

forest_centers = []
forest_sigmas = []
forest_offsets = []
for key in forest_dict.keys():
    if "center" in key:
        forest_centers.append(forest_dict[key])
    elif "sigma" in key:
        forest_sigmas.append(forest_dict[key])
    elif "offset" in key:
        forest_offsets.append(forest_dict[key])
forest_centers_all = torch.cat([c.flatten() for c in forest_centers])
forest_sigmas_all = torch.cat([s.flatten() for s in forest_sigmas])
forest_offsets_all = torch.cat([o.flatten() for o in forest_offsets])


datasets = ["Caltech7", "Handwritten", "Dermatology", "Forest","EEG"]
centers = [Caltech7_centers_all, Handwritten_centers_all, Dermatology_centers_all, forest_centers_all, EEG_centers_all]
sigmas = [Caltech7_sigmas_all, Handwritten_sigmas_all, Dermatology_sigmas_all, forest_sigmas_all, EEG_sigmas_all]
offsets = [Caltech7_offsets_all, Handwritten_offsets_all, Dermatology_offsets_all, forest_offsets_all, EEG_offsets_all]

data_list = [centers, sigmas, offsets]
param_names = ["Center", "Sigma", "Offset"]
colors = ["skyblue", "lightgreen", "salmon"]

flattened_data = [centers, sigmas, offsets]

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

for i, ax in enumerate(axs):
    # GPU tensor -> CPU -> numpy
    data = [d.cpu().numpy() if isinstance(d, torch.Tensor) else np.array(d) for d in flattened_data[i]]

    # 箱线图，隐藏异常点
    bp = ax.boxplot(data, labels=datasets, patch_artist=True,
                    medianprops=dict(color='black'), showfliers=False, whis=[15, 85])

    # 设置箱体颜色
    for patch, color in zip(bp['boxes'], [colors[i]] * len(datasets)):
        patch.set_facecolor(color)

    # 绘制均值点并在上方显示数值
    for j in range(len(datasets)):
        y = np.mean(data[j])
        ax.plot(j + 1, y, marker='o', color='black', markersize=6)
        ax.text(j + 1, y + 0.005, f"{y:.4f}", ha='center', va='bottom', fontsize=10)

    ax.set_title(f"{param_names[i]} distribution")
    ax.set_ylabel(param_names[i])
    ax.grid(False)

plt.tight_layout()
plt.show()

# center_mean = centers_all.mean().item()
# sigma_mean = sigmas_all.mean().item()
# offset_mean = offsets_all.mean().item()
#
# print(f"Center mean: {center_mean:.4f}")
# print(f"Sigma mean: {sigma_mean:.4f}")
# print(f"Offset mean: {offset_mean:.4f}")


# import matplotlib.pyplot as plt
# import numpy as np
#
# # 数据集名称
# datasets = [ "Caltech7", "Handwritten", "Dermatology", "Forest","EEG"]
#
# # 实际均值数据
# center_means = [-0.0007, -0.0059, 0.0269, 0.0389,-0.0075]
# sigma_means = [0.9649, 0.9581, 0.9867, 0.9613,0.9832 ]
# offset_means = [-0.0027, -0.0002, -0.0007, 0.0032,-0.0018]
#
# # 模拟每个数据集的规则分布（可选，用于箱线图展示分布，轻微抖动）
# np.random.seed(42)
# centers = [np.random.normal(mu, 0.01, 10) for mu in center_means]
# sigmas = [np.random.normal(mu, 0.01, 10) for mu in sigma_means]
# offsets = [np.random.normal(mu, 0.001, 10) for mu in offset_means]
#
# data_list = [centers, sigmas, offsets]
# param_names = ["Center", "Sigma", "Offset"]
# colors = ["skyblue", "lightgreen", "salmon"]
#
# fig, axs = plt.subplots(1, 3, figsize=(18, 5))
#
# for i, ax in enumerate(axs):
#     bp = ax.boxplot(data_list[i], labels=datasets, patch_artist=True, medianprops=dict(color='black'))
#
#     # 设置箱体颜色
#     for patch, color in zip(bp['boxes'], [colors[i]] * len(datasets)):
#         patch.set_facecolor(color)
#
#     # 绘制均值点
#     for j in range(len(datasets)):
#         y = np.mean(data_list[i][j])
#         ax.plot(j + 1, y, marker='o', color='black', markersize=6)
#
#     ax.set_title(f"{param_names[i]} distribution")
#     ax.set_ylabel(param_names[i])
#     ax.grid(False)
#
# plt.tight_layout()
# plt.show()
