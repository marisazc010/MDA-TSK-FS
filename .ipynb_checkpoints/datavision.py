# import numpy as np
# import torch.nn as nn
# from sklearn.metrics import accuracy_score
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt
# from pytsk_MVC.gradient_descent.antecedent import AntecedentGMF, antecedent_init_center
# from pytsk_MVC.gradient_descent.callbacks import EarlyStoppingACC
# from pytsk_MVC.gradient_descent.training import Wrapper
# from pytsk_MVC.gradient_descent.tsk2 import TSK2
# from pytsk_MVC.gradient_descent.tsk3 import TSK3
# import os
# import torch
# from sklearn.decomposition import PCA
# from torch.utils.data import DataLoader
# from data import Multi_view_data
# import warnings
# warnings.filterwarnings("ignore")
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"#设置使用的gpu编号
#
#
# class AverageMeter(object):
#     """Computes and stores the average and current value"""
#
#     def __init__(self):
#         self.reset()
#
#     def reset(self):
#         self.val = 0
#         self.avg = 0
#         self.sum = 0
#         self.count = 0
#
#     def update(self, val, n=1):
#         self.val = val
#         self.sum += val * n
#         self.count += n
#         self.avg = self.sum / self.count
#
#
# class Autoencoder(nn.Module):
#     def __init__(self, input_dim, encoded_dim):
#         super(Autoencoder, self).__init__()
#         self.encoder = nn.Sequential(
#             nn.Linear(input_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, encoded_dim),
#         )
#         self.decoder = nn.Sequential(
#             nn.Linear(encoded_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, input_dim),
#         )
#
#     def forward(self, x):
#         encoded = self.encoder(x)
#         decoded = self.decoder(encoded)
#         return decoded
#
#
# def train_and_evaluate(pca_dim,method='pca'):
#     import argparse
#     parser = argparse.ArgumentParser()
#
#     parser.add_argument('--batch-size', type=int, default=8, metavar='N',
#                         help='input batch size for training [default: 100]')
#     parser.add_argument('--epochs', type=int, default=256, metavar='N',
#                         help='number of epochs to train [default: 500]')
#     parser.add_argument('--lambda-epochs', type=int, default=50, metavar='N',
#                         help='gradually increase the value of lambda from 0 to 1')
#     parser.add_argument('--lr', type=float, default=0.0003, metavar='LR',  # 0.0003
#                         help='learning rate')
#     args = parser.parse_args()
#
#     # datasetName:Caltech7_3views,corel_image,EEG_dwt_wav,handwritten,mul_dermatology,
#     # mul_forest_type,mul_MSRC3,mul_SPECTF,mul_image_segmentation,train_test,train_test_3
#     # merge_data
#
#     # args.dataSetName = 'Handwritten_numerals'
#     # args.dataSetName = 'Caltech101-7'
#     args.dataSetName = 'train_hzq'
#     # --------------------------------------------------------------------------------
#     '''
#     DataLoader
#
#     就是数据加载器，结合了数据集和取样器，并且可以提供多个线程处理数据集。
#     在训练模型时使用到此函数，用来把训练数据分成多个小组，此函数每次抛出一组数据。直至把所有的数据都抛出。就是做一个数据的初始化。
#     batch_size:分支数（分成的小组个数）
#     shuffle=True：表示在每个epoch重新打乱洗牌
#     '''
#     import os
#
#     print("当前工作目录:", os.getcwd())
#     # 重新加载数据集，因为你对数据修改了，需要重新开始
#     train_loader = torch.utils.data.DataLoader(
#         Multi_view_data(args.dataSetName, train=True), batch_size=args.batch_size, shuffle=True)
#     test_loader = torch.utils.data.DataLoader(
#         Multi_view_data(args.dataSetName, train=False), batch_size=args.batch_size, shuffle=False)
#
#     args.views = len(train_loader.dataset.X)
#     args.dims = []
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#
#     pca_models = dict()
#
#     # PCA降维
#     for i in range(args.views):
#         X_train_full = train_loader.dataset.X[i]
#         X_test_full = test_loader.dataset.X[i]
#         if method == 'pca':
#             if pca_dim == -1:
#                 # 不降维，使用原始维度
#                 train_loader.dataset.X[i] = X_train_full
#                 test_loader.dataset.X[i] = X_test_full
#                 args.dims.append([X_train_full.shape[1]])
#                 continue
#             n_components_max = min(X_train_full.shape[0], X_train_full.shape[1])
#             reduced_dims = min(pca_dim, n_components_max)  # 用传入的降维维度
#
#             pca = PCA(n_components=reduced_dims, random_state=42)
#             X_train_pca = pca.fit_transform(X_train_full)
#             X_test_pca = pca.transform(X_test_full)
#
#             train_loader.dataset.X[i] = X_train_pca
#             test_loader.dataset.X[i] = X_test_pca
#             pca_models[i] = pca
#             args.dims.append([reduced_dims])
#
#         elif method == 'ae':
#             # Autoencoder 降维
#             input_dim = X_train_full.shape[1]
#             encoded_dim = min(pca_dim, input_dim)
#
#             ae = Autoencoder(input_dim, encoded_dim).to(device)
#             optimizer = torch.optim.Adam(ae.parameters(), lr=1e-3)
#             loss_fn = nn.MSELoss()
#
#             X_tensor = torch.tensor(X_train_full, dtype=torch.float32).to(device)
#             for epoch in range(200):
#                 ae.train()
#                 output = ae(X_tensor)
#                 loss = loss_fn(output, X_tensor)
#                 optimizer.zero_grad()
#                 loss.backward()
#                 optimizer.step()
#
#             # 降维编码
#             ae.eval()
#             with torch.no_grad():
#                 train_encoded = ae.encoder(X_tensor).cpu().numpy()
#                 test_encoded = ae.encoder(torch.tensor(X_test_full, dtype=torch.float32).to(device)).cpu().numpy()
#
#             train_loader.dataset.X[i] = train_encoded
#             test_loader.dataset.X[i] = test_encoded
#             args.dims.append([encoded_dim])
#         else:
#             raise ValueError(f"Unknown dimensionality reduction method: {method}")
#
#     # 初始化TSK模型相关代码保持不变（简化示范）
#     n_class = len(np.unique(train_loader.dataset.y))
#     n_rule = 51
#     lr = 0.0005
#     weight_decay = 1e-8
#     order = 1
#     init_center = dict()
#     for i in range(args.views):
#         init_center[i] = antecedent_init_center(train_loader.dataset.X[i], train_loader.dataset.y,
#                                                 n_rule=n_rule, method="kmean", n_init=20)
#     gmf = dict()
#     for i in range(args.views):
#         gmf[i] = nn.Sequential(
#             AntecedentGMF(in_dim=train_loader.dataset.X[i].shape[1], n_rule=n_rule, high_dim=True, init_center=init_center[i]),
#             nn.LayerNorm(n_rule),
#             nn.ReLU(),
#         )
#
#     model = TSK3(n_class, args.views, in_dims=args.dims, out_dim=n_class,
#                  n_rule=n_rule, antecedent=gmf, lambda_epochs=args.lambda_epochs, order=order,
#                  precons=None)
#
#     ante_param, other_param = [], []
#     for n, p in model.named_parameters():
#         if "center" in n or "sigma" in n:
#             ante_param.append(p)
#         else:
#             other_param.append(p)
#
#     optimizer = torch.optim.AdamW([
#         {'params': ante_param, "weight_decay": 0},
#         {'params': other_param, "weight_decay": weight_decay}
#     ], lr=lr)
#
#     # 划分验证集
#     x_train, x_val = dict(), dict()
#     for i in range(args.views):
#         X_view = train_loader.dataset.X[i]
#         y_view = train_loader.dataset.y
#         x_train[i], x_val[i], y_train, y_val = train_test_split(
#             X_view, y_view, test_size=0.2, stratify=y_view, random_state=2
#         )
#
#     EACC = EarlyStoppingACC(x_val, y_val, verbose=0, patience=20, save_path="tmp.pkl")
#
#     wrapper = Wrapper(model, optimizer=optimizer, criterion=None, batch_size=args.batch_size,
#                       epochs=args.epochs, callbacks=[EACC], ur=0, ur_tau=1 / n_class)
#
#     wrapper.fit(x_train, y_train)
#     wrapper.load("tmp.pkl")
#
#     y_pred, test_loss = wrapper.predict(test_loader.dataset.X, test_loader.dataset.y, wrapper.cur_epoch)
#     final_acc = accuracy_score(test_loader.dataset.y, y_pred)
#
#     print(f"PCA降维维度: {pca_dim} -> 测试集准确率: {final_acc:.4f}")
#     return final_acc
#
# if __name__ == "__main__":
#     dims_to_test = [8, 16, 32, 64, 72,-1]  # 要测试的PCA维度
#
#     repeats = 50  # 每个维度训练5次
#     results_mean = []
#     results_std = []
#     all_results = {}
#     import os
#
#     os.makedirs("PCA_result", exist_ok=True)
#
#     for dim in dims_to_test:
#         acc_list = []
#         print(f"\n=== 开始测试 PCA维度={dim}，重复 {repeats} 次训练 ===")
#         for i in range(repeats):
#             acc = train_and_evaluate(dim)
#             acc_list.append(acc)
#             print(f"第{i+1}次训练，准确率: {acc:.4f}")
#
#         mean_acc = np.mean(acc_list)
#         std_acc = np.std(acc_list)
#         all_results[dim] = (mean_acc, std_acc)
#         print(f"PCA维度={dim} 平均准确率: {mean_acc:.4f}, 标准差: {std_acc:.4f}")
#         results_mean.append(mean_acc)
#         results_std.append(std_acc)
#
#         filename = os.path.join("PCA_result", f"pca降维到{dim}结果.txt")
#         with open(filename, "w", encoding="utf-8") as f:
#             f.write(f"PCA降维维度: {dim}\n")
#             f.write(f"多次准确率: {acc_list}\n")
#             f.write(f"平均准确率: {mean_acc:.4f}\n")
#             f.write(f"标准差: {std_acc:.4f}\n")
#         print(f"保存结果到 {filename}")
#
#     # 绘图：平均准确率及误差条
#     means = [all_results[d][0] for d in dims_to_test]
#     stds = [all_results[d][1] for d in dims_to_test]
#     x_pos = range(len(dims_to_test))
#
#     import matplotlib.pyplot as plt
#     from matplotlib.font_manager import FontProperties
#
#     # 方法1：全局设置字体
#     plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题（SimHei是黑体）
#     plt.rcParams['axes.unicode_minus'] = False  # 解决负号'-'显示为方块的问题
#
#     plt.figure(figsize=(8, 6))
#     plt.errorbar(x_pos, means, yerr=stds, fmt='-o', capsize=5)
#
#     plt.xticks(ticks=x_pos, labels=dims_to_test)
#
#     # 设置y轴范围
#     plt.ylim(0, 1)
#     plt.xlabel("PCA降维维度")
#     plt.ylabel("测试集准确率")
#     plt.title("不同PCA降维维度对模型准确率的影响（多次训练平均）")
#     plt.grid(True)
#     plt.show()
#
#     # dims_to_test = [32, 64, 128, 256, 512, 1024]  # 要测试的AE降维维度，-1表示不降维
#     # dims_to_test = [189182, 94596, 47298, 23649, 11824, 5912, 2956]
#     # repeats = 10  # 每个维度训练50次
#     # results_mean = []
#     # results_std = []
#     # all_results = {}
#     #
#     # import os
#     #
#     # os.makedirs("AE_result", exist_ok=True)
#     #
#     # for dim in dims_to_test:
#     #     acc_list = []
#     #     print(f"\n=== 开始测试 Autoencoder降维维度={dim}，重复 {repeats} 次训练 ===")
#     #     for i in range(repeats):
#     #         acc = train_and_evaluate(dim, method='ae')  # 设置method='ae'使用Autoencoder降维
#     #         acc_list.append(acc)
#     #         print(f"第{i + 1}次训练，准确率: {acc:.4f}")
#     #
#     #     mean_acc = np.mean(acc_list)
#     #     std_acc = np.std(acc_list)
#     #     all_results[dim] = (mean_acc, std_acc)
#     #     print(f"AE降维维度={dim} 平均准确率: {mean_acc:.4f}, 标准差: {std_acc:.4f}")
#     #     results_mean.append(mean_acc)
#     #     results_std.append(std_acc)
#     #
#     #     filename = os.path.join("AE_result", f"AE降维到{dim}结果.txt")
#     #     with open(filename, "w", encoding="utf-8") as f:
#     #         f.write(f"AE降维维度: {dim}\n")
#     #         f.write(f"多次准确率: {acc_list}\n")
#     #         f.write(f"平均准确率: {mean_acc:.4f}\n")
#     #         f.write(f"标准差: {std_acc:.4f}\n")
#     #     print(f"保存结果到 {filename}")
#     #
#     # # 绘图：平均准确率及误差条
#     # means = [all_results[d][0] for d in dims_to_test]
#     # stds = [all_results[d][1] for d in dims_to_test]
#     # x_pos = range(len(dims_to_test))
#     #
#     # import matplotlib.pyplot as plt
#     #
#     # plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文
#     # plt.rcParams['axes.unicode_minus'] = False
#     #
#     # plt.figure(figsize=(8, 6))
#     # plt.errorbar(x_pos, means, yerr=stds, fmt='-o', capsize=5)
#     #
#     # plt.xticks(ticks=x_pos, labels=dims_to_test)
#     # plt.ylim(0, 1)  # y轴从0到1
#     # plt.xlabel("Autoencoder降维维度")
#     # plt.ylabel("测试集准确率")
#     # plt.title("不同AE降维维度对模型准确率的影响（多次训练平均）")
#     # plt.grid(True)
#     # plt.show()
#
#
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from data import Multi_view_data
import warnings
warnings.filterwarnings("ignore")

# CNN 模型定义
class SimpleCNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(SimpleCNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--batch-size', type=int, default=8)
    # parser.add_argument('--epochs', type=int, default=50)
    # parser.add_argument('--lr', type=float, default=0.001)
    # parser.add_argument('--model-type', type=str, choices=['svm', 'mlp', 'cnn'], default='mlp')
    # parser.add_argument('--dataSetName', type=str, default='train_hzq')
    # args = parser.parse_args()
    #
    # train_loader = DataLoader(Multi_view_data(args.dataSetName, train=True), batch_size=args.batch_size, shuffle=True)
    # test_loader = DataLoader(Multi_view_data(args.dataSetName, train=False), batch_size=args.batch_size, shuffle=False)
    # dataset = Multi_view_data(args.dataSetName, train=True)
    #
    # views = dataset.X
    # labels = dataset.y
    # n_class = len(np.unique(labels))
    #
    # # 多视图合并为单一输入特征
    # def merge_views(X_dict):
    #     return np.concatenate([X for X in X_dict.values()], axis=1)
    #
    # X_merged = merge_views({i: views[i] for i in range(len(views))})
    # X_train, X_val, y_train, y_val = train_test_split(X_merged, labels, test_size=0.2, stratify=labels, random_state=42)
    #
    # if args.model_type == 'svm':
    #     clf = SVC(kernel='rbf', probability=True)
    #     clf.fit(X_train, y_train)
    #     y_pred = clf.predict(merge_views({i: test_loader.dataset.X[i] for i in range(len(views))}))
    #     print("[SVM] ACC: {:.4f}".format(accuracy_score(test_loader.dataset.y, y_pred)))
    #
    # elif args.model_type == 'mlp':
    #     clf = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, learning_rate_init=args.lr)
    #     clf.fit(X_train, y_train)
    #     y_pred = clf.predict(merge_views({i: test_loader.dataset.X[i] for i in range(len(views))}))
    #     print("[MLP] ACC: {:.4f}".format(accuracy_score(test_loader.dataset.y, y_pred)))
    #
    # elif args.model_type == 'cnn':
    #     # 使用简单前馈神经网络替代CNN（无图像结构）作为占位
    #     input_dim = X_train.shape[1]
    #     model = SimpleCNN(input_dim=input_dim, num_classes=n_class)
    #     model.train()
    #     optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    #     criterion = nn.CrossEntropyLoss()
    #
    #     X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    #     y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    #
    #     for epoch in range(args.epochs):
    #         optimizer.zero_grad()
    #         output = model(X_train_tensor)
    #         loss = criterion(output, y_train_tensor)
    #         loss.backward()
    #         optimizer.step()
    #
    #     model.eval()
    #     X_test_tensor = torch.tensor(merge_views({i: test_loader.dataset.X[i] for i in range(len(views))}), dtype=torch.float32)
    #     y_pred = model(X_test_tensor).argmax(dim=1).numpy()
    #     print("[CNN] ACC: {:.4f}".format(accuracy_score(test_loader.dataset.y, y_pred)))



    # import torch
    #
    # # 加载 .pt 文件
    # attn_weights = torch.load("attn_weights_run1_rule51.pt")
    #
    # print(attn_weights)  # 打印整个张量
    # print(attn_weights.shape)  # 查看形状，例如 [1, 51] 或 [10, 51]

    # import torch
    # import matplotlib.pyplot as plt
    # import numpy as np
    #
    # # 假设这是你保存的注意力权重
    # attn_weights = torch.tensor([[0.0189, 0.0248, 0.0097, 0.0224, 0.0088, 0.0109, 0.0511,
    #                               0.0331, 0.0229, 0.0221, 0.0272, 0.0420, 0.0208, 0.0139,
    #                               0.0110, 0.0212, 0.0151, 0.0186, 0.0286, 0.0094, 0.0088,
    #                               0.0180, 0.0154, 0.0367, 0.0166, 0.0239, 0.0293, 0.0207,
    #                               0.0243, 0.0080, 0.0085, 0.0099, 0.0145, 0.0332, 0.0222,
    #                               0.0155, 0.0168, 0.0238, 0.0150, 0.0130, 0.0054, 0.0288,
    #                               0.0140, 0.0118, 0.0154, 0.0157, 0.0330, 0.0112, 0.0147,
    #                               0.0313, 0.0124]])
    #
    # # 转成 NumPy
    # weights = attn_weights.numpy().flatten()
    # rule_idx = np.arange(1, len(weights) + 1)
    #
    # # 绘制柱状图
    # import matplotlib
    #
    # matplotlib.use('Agg')  # 非交互式后端
    #
    # import matplotlib.pyplot as plt
    #
    # # 绘图代码
    # plt.figure(figsize=(12, 4))
    # plt.bar(rule_idx, weights, color='skyblue')
    # plt.xlabel('Rule Index')
    # plt.ylabel('Attention Weight')
    # plt.title('Attention Weights of Single Sample')
    # plt.xticks(rule_idx[::2])
    # plt.ylim(0, max(weights) * 1.2)
    # plt.tight_layout()
    #
    # # 保存到文件
    # plt.savefig("attention_bar.png", dpi=300)
    # plt.close()
    # print("柱状图已保存到 attention_bar.png")


    # import matplotlib
    #
    # matplotlib.use('Agg')  # 非交互式后端
    # import torch
    # import matplotlib.pyplot as plt
    # import numpy as np
    #
    # # 注意力权重张量
    # attn_weights = torch.tensor([[0.0189, 0.0248, 0.0097, 0.0224, 0.0088, 0.0109, 0.0511,
    #                               0.0331, 0.0229, 0.0221, 0.0272, 0.0420, 0.0208, 0.0139,
    #                               0.0110, 0.0212, 0.0151, 0.0186, 0.0286, 0.0094, 0.0088,
    #                               0.0180, 0.0154, 0.0367, 0.0166, 0.0239, 0.0293, 0.0207,
    #                               0.0243, 0.0080, 0.0085, 0.0099, 0.0145, 0.0332, 0.0222,
    #                               0.0155, 0.0168, 0.0238, 0.0150, 0.0130, 0.0054, 0.0288,
    #                               0.0140, 0.0118, 0.0154, 0.0157, 0.0330, 0.0112, 0.0147,
    #                               0.0313, 0.0124]])
    #
    # weights = attn_weights.numpy().flatten()
    # rule_idx = np.arange(1, len(weights) + 1)
    #
    # # 定义高亮规则索引（从1开始计）
    # highlight_rules = [7, 12, 24, 34, 47, 50]  # 论文分析中提到的权重高的规则
    #
    # # 生成颜色列表
    # colors = ['orange' if i in highlight_rules else 'skyblue' for i in rule_idx]
    #
    # # 绘制柱状图
    # plt.figure(figsize=(12, 4))
    # plt.bar(rule_idx, weights, color=colors)
    # plt.xlabel('Rule Index')
    # plt.ylabel('Attention Weight')
    # plt.title('Attention Weights of Single Sample (Highlighted Key Rules)')
    # plt.xticks(rule_idx[::2])
    # plt.ylim(0, max(weights) * 1.2)
    #
    # # 添加图例
    # import matplotlib.patches as mpatches
    #
    # blue_patch = mpatches.Patch(color='skyblue', label='Normal Rule')
    # orange_patch = mpatches.Patch(color='orange', label='Key Rule')
    # plt.legend(handles=[blue_patch, orange_patch])
    #
    # plt.tight_layout()
    # plt.savefig("attention_bar_highlight.png", dpi=300)
    # plt.show()
    import matplotlib

    matplotlib.use('Agg')  # 非交互式后端
    import numpy as np
    import matplotlib.pyplot as plt

    # 加载某个视图的平均权重
    view_idx = 0
    avg_attn = np.load(f"Caltech7avg_attn_view{view_idx}.npy")

    # 找出权重最高的前5条规则
    top_k = 5
    top_indices = np.argsort(avg_attn)[-top_k:]

    # 设置颜色：默认蓝色，top_k 用红色
    colors = ['skyblue'] * len(avg_attn)
    for idx in top_indices:
        colors[idx] = 'orange'

    # 绘制柱状图
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(avg_attn)), avg_attn, color=colors)
    plt.xlabel("Rule Index")
    plt.ylabel("Average Attention Weight")
    plt.title(f"View {view_idx} - Average Attention Weight Distribution")
    plt.tight_layout()
    plt.show()

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    for view_idx in range(3):
        avg_attn = np.load(f"Caltech7avg_attn_view{view_idx}.npy")
        top_indices = np.argsort(avg_attn)[-5:]
        colors = ['skyblue'] * len(avg_attn)
        for idx in top_indices:
            colors[idx] = 'orange'

        axes[view_idx].bar(range(len(avg_attn)), avg_attn, color=colors)
        axes[view_idx].set_title(f"View {view_idx} - Average Attention Weight")
        axes[view_idx].set_xlabel("Rule Index")
        axes[view_idx].set_ylabel("Weight")

    plt.tight_layout()
    plt.show()

