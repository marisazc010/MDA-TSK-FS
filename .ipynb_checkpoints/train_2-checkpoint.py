'''
------------------------------------------------------
tsk的api
---------------------------------------------------
'''
import matplotlib

matplotlib.use('TkAgg')  # 或者 'Qt5Agg'，都行

import numpy as np
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pytsk_MVC.gradient_descent.antecedent import AntecedentGMF, antecedent_init_center
from pytsk_MVC.gradient_descent.callbacks import EarlyStoppingACC
from pytsk_MVC.gradient_descent.training import Wrapper

from pytsk_MVC.gradient_descent.tsk3 import TSK3
from AntecedentDeformableAttentionGMF import AntecedentDeformableAttentionGMF
import torch
import torch.nn.functional as F

import os
import torch
from torch.utils.data import DataLoader
from data import Multi_view_data
import warnings
warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"#设置使用的gpu编号

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class HistoryCallback:
    def __init__(self):
        self.losses = []
        self.accs = []

    # ----- batch callback -----
    def on_batch_begin(self, wrapper):
        pass

    def on_batch_end(self, wrapper):
        pass

    # ----- epoch callback -----
    def on_epoch_begin(self, wrapper):
        pass

    def on_epoch_end(self, wrapper):
        self.losses.append(wrapper.epoch_loss)
        self.accs.append(wrapper.epoch_acc)

import matplotlib.pyplot as plt

def smooth_curve(values, beta=0.9):
    """指数滑动平均法 (Exponential Moving Average)"""
    smoothed = []
    avg = 0
    for i, v in enumerate(values):
        avg = beta * avg + (1 - beta) * v
        # 修正偏差 (bias correction)
        smoothed.append(avg / (1 - beta**(i+1)))
    return smoothed
def plot_convergence(history, smooth=True, beta=0.9):
    """
    history: dict, 包含两个列表
        - history['loss']: 每个 epoch 的平均训练 loss
        - history['acc']: 每个 epoch 的平均训练 accuracy (0~1)
    """
    epochs = range(1, len(history["loss"]) + 1)

    loss = smooth_curve(history["loss"], beta) if smooth else history["loss"]
    acc  = smooth_curve(history["acc"], beta) if smooth else history["acc"]

    fig, ax1 = plt.subplots(figsize=(8,5))

    # 左 y 轴：Loss
    color = 'tab:blue'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    # ax1.plot(epochs, history["loss"], color=color, label='Train Loss')
    ax1.plot(epochs, loss, color='tab:blue', label='Train Loss')
    ax1.tick_params(axis='y')

    # 右 y 轴：Accuracy（百分比）
    # ax2 = ax1.twinx()
    # color = 'tab:blue'
    # ax2.set_ylabel('Accuracy (%)', color=color)
    # ax2.plot(epochs, [a*100 for a in history["acc"]], color=color, label='Train Accuracy')
    # ax2.tick_params(axis='y', labelcolor=color)

    # 标题和图例
    fig.suptitle('Model Convergence')
    fig.tight_layout()  # 避免标签被遮挡
    ax1.legend(loc='upper left')
    # ax2.legend(loc='upper right')

    plt.show()


def plot_attention_heatmap(attn_weights, sample_idx=0, save_path="attention_heatmap.png"):
    """
    绘制注意力权重热力图
    attn_weights: [B, R] 的张量，B是batch，R是规则数
    sample_idx:   要取的样本索引
    """
    weights = attn_weights[sample_idx].detach().cpu().numpy()
    plt.figure(figsize=(6, 4))
    plt.imshow(weights[np.newaxis, :], cmap='viridis', aspect='auto')
    plt.colorbar(label="Attention Weight")
    plt.yticks([])
    plt.xlabel("Rule Index")
    plt.title(f"Sample {sample_idx} Attention Weights")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"注意力热力图已保存到 {save_path}")

if __name__ == "__main__":# 如果模块(当前这个文件)是被直接运行的，则之后的代码代码块被运行，如果模块被import，则代码块不被运行。

    '''
    1、创建一个解析器——创建 ArgumentParser() 对象
    2、添加参数——调用 add_argument() 方法添加参数
    3、解析参数——使用 parse_args() 解析添加的参数
    作用：相当于赋值，例如 parser.add_argument('--batch-size', ..default=200..),得到args.batch-size=200
    '''
    all_acc = []
    for run_id in range(1, 2):  # 跑 20 遍
        print(f"===== 正在进行第 {run_id} 次训练 =====")

        import argparse
        parser = argparse.ArgumentParser()

        parser.add_argument('--batch-size', type=int, default=8, metavar='N',
                            help='input batch size for training [default: 100]')
        parser.add_argument('--epochs', type=int, default=256, metavar='N',
                            help='number of epochs to train [default: 500]')
        parser.add_argument('--lambda-epochs', type=int, default=50, metavar='N',
                            help='gradually increase the value of lambda from 0 to 1')
        parser.add_argument('--lr', type=float, default=0.0003, metavar='LR',#0.0003
                            help='learning rate')
        args = parser.parse_args()

        # datasetName:Caltech7_3views,corel_image,EEG_dwt_wav,handwritten,mul_dermatology,
        # mul_forest_type,mul_MSRC3,mul_SPECTF,mul_image_segmentation,train_test,train_test_3
        # merge_data

        # args.dataSetName = 'handwritten'
        args.dataSetName = 'Caltech7_3views'
        # args.dataSetName = 'EEG_dwt_wav'
        # args.dataSetName = 'mul_forest_type'
        # args.dataSetName = 'mul_dermatology'

        # args.dataSetName = 'mul_MSRC3'
        # args.dataSetName = 'EEG_dwt_wav'
        #--------------------------------------------------------------------------------

        import os

        print("当前工作目录:", os.getcwd())

        train_loader = torch.utils.data.DataLoader(
            Multi_view_data(args.dataSetName, train=True), batch_size=args.batch_size, shuffle=True)
        test_loader = torch.utils.data.DataLoader(
            Multi_view_data(args.dataSetName, train=False), batch_size=args.batch_size, shuffle=False)
        args.views = len(train_loader.dataset.X)  # 赋值
        args.dims = []#特征长度

        dataset = Multi_view_data(args.dataSetName, train=True)
        X_views = dataset.X





        for i in range(args.views):
            args.dims.append([train_loader.dataset.X[i].shape[1]])# 赋值
            # print(train_loader.dataset.X[i].shape[1])
            # print(args.dims)
        # --------- Define full TSK model ------------初始化tsk-------------------
        # print(type(args.dims))

        n_class = len(np.unique(train_loader.dataset.y))  # Num. of class
        #------------------------------------------------------------
        # Define TSK model parameters
        n_rule =51# Num. of rules
        lr = 0.0005  # learning rate
        weight_decay = 1e-8
        consbn = True
        order = 1
        init_center= dict()
        # --------- Define antecedent ------------
        # 使用kmean聚类---将个k个特征值聚成r个类，并返回r个类的中心值，【k，r】：k是特征数，r是每个特征的r个类中心值（r就是规则数）
        # for i in range(args.views):
        #     init_center[i] = antecedent_init_center(train_loader.dataset.X[i], train_loader.dataset.y,
        #                                             n_rule=n_rule,method="kmean",n_init=20)

        gmf=dict()
        BN=dict()
        for i in range(args.views):
            gmf[i] = nn.Sequential(
                AntecedentDeformableAttentionGMF(in_dim=train_loader.dataset.X[i].shape[1], n_rule=n_rule,
                                                 init_sigma=1.0,use_offset=True,use_attention=True),
                nn.LayerNorm(n_rule),
                nn.ReLU(),
            )


            # gmf[i] = nn.Sequential(
            # AntecedentGMF(in_dim=train_loader.dataset.X[i].shape[1], n_rule=n_rule, high_dim=True, init_center=init_center[i]),  # 初始化前件，设置中心
            # nn.LayerNorm(n_rule),  # 对对小批量输入应用层规范化，LN取的是同一个样本的不同通道做归一化，BN取不同样本的同一个通道的特征做归一化（不适用于小分支情况）；。
            # nn.ReLU(),  # 激活函数
            #
            # )

        model = TSK3(n_class, args.views, in_dims=args.dims, out_dim=n_class,
                     n_rule=n_rule, antecedent=gmf, lambda_epochs=args.lambda_epochs,order=order,
                     precons=None)
        # ----------------- optimizer ----------------------------
        ante_param, other_param = [], []
        # print("模型维度类型是：")
        # print(type(model.in_dims))
        # print(model.in_dims)

        for n, p in model.named_parameters():
            if "center" in n or "sigma" in n:
                ante_param.append(p)
            else:
                other_param.append(p)


        optimizer = torch.optim.AdamW([
            {'params': ante_param, "weight_decay": 0},
            {'params': other_param, "weight_decay": weight_decay}
        ], lr=lr)


        # ----------------- split 20% data for earlystopping -----------------
        # x_train, x_val= dict(), dict()
        # for i in range(args.views):
        #     x_train[i], x_val[i], y_train, y_val = train_test_split(train_loader.dataset.X[i],
        #                                                             train_loader.dataset.y,
        #                                                             test_size=0.2,
        #                                                             stratify=train_loader.dataset.y,#按y比例分层抽样，通过用于分类问题
        #                                                             random_state=2,)  # 再分数据

        # ----------------- split 20% data for earlystopping -----------------
        x_train, x_val = dict(), dict()
        for i in range(args.views):
            X_view = train_loader.dataset.X[i]
            y_view = train_loader.dataset.y
            x_train[i], x_val[i], y_train, y_val = train_test_split(
                X_view, y_view, test_size=0.2, stratify=y_view, random_state=2
            )

            # 如果你希望 x_val 使用同样的 PCA 降维（这里已经是降维后的，所以不需要 transform）
            # 否则：使用 raw 数据 + transform。此处可跳过，因为 train_loader 里的已经是降维后的。

        # ----------------- define the earlystopping callback -----------------
        # 分类,初始化---patience=40：当结果40次没有变化是，结束训练，
        # EACC=dict()
        # for i in range(args.views):
        EACC = EarlyStoppingACC(x_val, y_val, verbose=1, patience=50, save_path="tmp.pkl")


        # 训练
        # wrapper=dict()
        # for i in range(args.views):
        # ur = 1.  # must > 0--相当与开关
        # ur_tau=0.9# a float number between 0 and 1
        history_cb = HistoryCallback()

        wrapper = Wrapper(model, optimizer=optimizer, criterion=None, batch_size=args.batch_size,
                          epochs=args.epochs, callbacks=[EACC,history_cb], ur=0, ur_tau=1 / n_class)  # 仅初始化




        wrapper.fit(x_train, y_train)
        wrapper.load("tmp.pkl")  # 保存模型

        import time

        # 1. 准备模型
        model_test = wrapper.model
        device = next(model_test.parameters()).device  # 获取模型所在的 device
        model_test.eval()

        # 2. 计算参数量
        total_params = sum(p.numel() for p in model_test.parameters() if p.requires_grad)
        print(f"📊 [Run {run_id}] Total Parameters: {total_params / 1e6:.4f} M")

        # 3. 准备假数据 (根据当前数据集的维度 args.dims)
        # args.dims 格式类似于 [[48], [40], [254]]
        dummy_input = []
        for d in args.dims:
            # Batch size = 1 (模拟单样本实时推理)
            dim_val = d[0]
            dummy_input.append(torch.randn(1, dim_val).to(device))

        # 4. 测速
        # 预热
        with torch.no_grad():
            for _ in range(50):
                _ = model_test(dummy_input)

        # 计时
        iterations = 1000
        start_time = time.time()
        with torch.no_grad():
            for _ in range(iterations):
                _ = model_test(dummy_input)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

        avg_time = (time.time() - start_time) / iterations * 1000  # ms
        print(f"⏱️ [Run {run_id}] Inference Time: {avg_time:.4f} ms")
        print("-" * 30)

        y_pred,test_loss = wrapper.predict(test_loader.dataset.X,test_loader.dataset.y,wrapper.cur_epoch)
        final_acc = accuracy_score(test_loader.dataset.y, y_pred)

        print("[MVD-TSK-FS] ACC: {:.4f}".format(accuracy_score(test_loader.dataset.y, y_pred)))
        all_acc.append(final_acc)

        # 假设 history_cb 是你之前记录的 HistoryCallback 对象
        # plot_convergence({
        #     "loss": history_cb.losses,
        #     "acc": history_cb.accs
        # })
        #
        # history = {
        #     "loss": history_cb.losses,
        #     "acc": history_cb.accs
        # }
        #
        # import json
        #
        # with open(f"history_EEG_dwt_wav.json", "w") as f:
        #     json.dump(history, f)


        # torch.save(model.state_dict(), "mul_forest_type_model.pth")
        # with torch.no_grad():
        #     device = next(model.parameters()).device
        #     sample_input = [torch.tensor(test_loader.dataset.X[i][:1], dtype=torch.float32).to(device)
        #                     for i in range(args.views)]
        #     attn_module = model.antecedent[0][0]
        #     _, attn_weights = attn_module(sample_input[0], return_attn=True)
        #
        #     # torch.save(attn_weights.cpu(), f"attn_weights_run{run_id}_rule51.pt")
        #     # print(f"Attention weights saved: attn_weights_run{run_id}_rule51.pt")
        #
        #     # plot_attention_heatmap(attn_weights, sample_idx=0,
        #     #                        save_path=f"attn_heatmap_run{run_id}rule51.png")
        #     print(f"sample_input[{i}].shape = {sample_input[i].shape}")
        #
        #     all_attn_weights = []
        #     for i in range(len(test_loader.dataset.y)):
        #         _, attn_weights = attn_module(sample_input[i], return_attn=True)
        #         all_attn_weights.append(attn_weights.cpu())
        #     torch.save(torch.stack(all_attn_weights), "Caltech7_all_attn_weights.pt")

        # with torch.no_grad():
        #     device = next(model.parameters()).device
        #
        #     all_views_avg_attn = {}
        #
        #     for view_idx in range(args.views):
        #         # 拼接训练集和测试集的数据
        #         X_all = np.concatenate([train_loader.dataset.X[view_idx], test_loader.dataset.X[view_idx]], axis=0)
        #         n_samples = X_all.shape[0]
        #
        #         attn_module = model.antecedent[view_idx][0]  # 第 0 层是注意力模块
        #         attn_list = []
        #
        #         for s_idx in range(n_samples):
        #             sample_tensor = torch.tensor(X_all[s_idx], dtype=torch.float32, device=device).unsqueeze(0)
        #             _, attn_weights = attn_module(sample_tensor, return_attn=True)  # shape: [1, n_rule]
        #             attn_list.append(attn_weights.squeeze(0).cpu().numpy())
        #
        #         attn_array = np.stack(attn_list, axis=0)  # shape: [n_samples, n_rule]
        #         avg_attn = attn_array.mean(axis=0)  # shape: [n_rule]
        #
        #         # 保存平均注意力
        #         # np.save(f"Caltech7avg_attn_view{view_idx}.npy", avg_attn)
        #         # print(f"Caltech7View {view_idx} 平均注意力已保存: Caltech7avg_attn_view{view_idx}.npy")
        #
        #         all_views_avg_attn[view_idx] = avg_attn
        #
        #     # 如果需要保存所有视图的完整注意力权重
        #     np.save("EEG all_attn_weights.npy", all_views_avg_attn,allow_pickle=True)
        #     # torch.save(torch.stack(all_views_avg_attn), "Caltech7_all_attn_weights.pt")
        #     print("全部视图平均注意力权重已保存: EEG all_attn_weights")

    mean_acc = np.mean(all_acc)
    std_acc = np.std(all_acc)

    print(f"\n===== {len(all_acc)} 次训练的平均 ACC: {mean_acc:.4f}, 标准差: {std_acc:.4f} =====")




    #     with open(EACC.log_file, "a") as f:
    #         f.write("[MVD-TSK-FS] ACC: {:.4f}\n".format(final_acc))
    #
    #     print(f"训练日志已保存到 {EACC.log_file}")
    #
    # import os
    # import re
    # import pandas as pd
    #
    # # 指定日志文件存放的目录
    # log_dir = "output_89"
    # log_files = sorted([f for f in os.listdir(log_dir) if f.startswith("output_") and f.endswith(".txt")],
    #                    key=lambda x: int(x.split("_")[1].split(".")[0]))  # 按编号排序
    #
    # # 初始化 DataFrame 存储数据
    # data = []
    #
    # # 正则表达式，用于提取 Epoch 和 ACC
    # epoch_pattern = r"\[Epoch\s+(\d+)\]"  # 匹配 [Epoch XX]，提取数字
    # acc_pattern = r"ACC:\s+([\d\.]+),"  # 匹配 ACC: 数字（包含小数）
    # best_acc_pattern = r"Best ACC:\s+([\d\.]+)"  # 匹配 Best ACC: 数字（包含小数）
    # final_acc_pattern = r"\[MVD-TSK-FS\] ACC:\s+([\d\.]+)"  # 匹配最终的 ACC
    #
    # for file in log_files:
    #     file_path = os.path.join(log_dir, file)
    #
    #     with open(file_path, "r") as f:
    #         lines = f.readlines()
    #
    #     # 提取 Epoch 训练日志
    #     epoch_logs = []
    #     final_acc = None
    #     for line in lines:
    #         print(f"Log line: {line.strip()}")  # 打印出每行的日志内容
    #
    #         # 匹配 Epoch
    #         epoch_match = re.search(epoch_pattern, line)
    #         if epoch_match:
    #             epoch = int(epoch_match.group(1))  # 提取 Epoch
    #
    #             # 匹配 ACC 和 Best ACC
    #             acc_match = re.search(acc_pattern, line)
    #             best_acc_match = re.search(best_acc_pattern, line)
    #
    #             if acc_match and best_acc_match:
    #                 acc = float(acc_match.group(1))  # 提取 ACC
    #                 best_acc = float(best_acc_match.group(1))  # 提取 Best ACC
    #
    #                 # 添加到 epoch_logs 中
    #                 epoch_logs.append([file, epoch, acc, best_acc])
    #
    #         # 匹配最终 ACC
    #         final_acc_match = re.search(final_acc_pattern, line)
    #         if final_acc_match:
    #             final_acc = float(final_acc_match.group(1))  # 提取最终 ACC
    #
    #     # 如果日志存在 epoch_logs，则追加最终 ACC 结果
    #     for row in epoch_logs:
    #         row.append(final_acc)
    #         data.append(row)
    #
    # # 打印调试信息，检查 data 是否有内容
    # print(f"Total data rows: {len(data)}")  # 输出数据行数
    # if len(data) > 0:
    #     print(f"First row of data: {data[0]}")  # 输出第一行数据
    #
    # # 如果有数据，则创建 DataFrame
    # if data:
    #     df = pd.DataFrame(data, columns=["File", "Epoch", "ACC", "Best ACC", "Final ACC"])
    #
    #     # 保存为 CSV 文件
    #     df.to_csv("training_results_89.csv", index=False)
    #
    #     # 保存为 Excel 文件
    #
    #
    #     print("训练日志已转换为表格，保存为 'training_results_89.csv'")
    # else:
    #     print("没有数据被提取，检查日志文件的格式")
