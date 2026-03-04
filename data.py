import numpy as np
import pandas as pd
import scipy.io as sio

import h5py
import sklearn
from sklearn.datasets import make_classification
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from loadDatasets import loadDatasets
import sklearn
# from cca_zoo.data.deep import NumpyDataset, check_dataset, get_dataloaders
# from cca_zoo.deepmodels import architectures
# from cca_zoo.models import CCA
import numpy as np
# import pytorch_lightning as pl
# from cca_zoo.deepmodels import DCCA
from sklearn.model_selection import train_test_split
import torch
#--------------loader dataset---------------
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch.nn as nn
from loadDatasets import loadDatasets
import torch.optim as optim
# from pytorch_lightning.callbacks import EarlyStopping

# from pytsk.gradient_descent import EarlyStoppingACC, Wrapper, antecedent_init_center, AntecedentGMF, TSK
import os

"""
Deep CCA for more than 2 views
=================================

This example demonstrates how to easily train Deep CCA models and variants
"""

# import pytorch_lightning as pl

# from cca_zoo.deepmodels import (
#     DCCA,
#     DTCCA,
#     objectives,
#     DCCA_EigenGame,
# )
# from cca_zoo.deepmodels import architectures


# # Define weight initialization function
# def initialize_weights(m):
#     if isinstance(m, nn.Linear):
#         nn.init.xavier_uniform_(m.weight)
#         if m.bias is not None:
#             nn.init.constant_(m.bias, 0)

class Multi_view_data(Dataset):
    """
    load multi-view data
    系列解释：https://cloud.tencent.com/developer/article/2072266#:~:text=dataloader%20%E5%8F%82%E6%95%B0%EF%BC%9A%20dataset%EF%BC%9A%E4%BC%A0%E5%85%A5%E7%9A%84%E6%95%B0%E6%8D%AE%20shuffle%20%3D%20True%3A%E6%98%AF%E5%90%A6%E6%89%93%E4%B9%B1%E6%95%B0%E6%8D%AE%20collate_fn%20%EF%BC%9A%E4%BD%BF%E7%94%A8%E8%BF%99%E4%B8%AA%E5%8F%82%E6%95%B0%E5%8F%AF%E4%BB%A5%E8%87%AA%E5%B7%B1%E6%93%8D%E4%BD%9C%E6%AF%8F%E4%B8%AAbatch%E7%9A%84%E6%95%B0%E6%8D%AE,DataLoader%28dataset%2C%20batch_size%20%3D%202%2C%20shuffle%20%3DTrue%2Ccollate_fn%20%3D%20mycollate%29

    """



    def __init__(self, data_Name, train=True):
        """
        :param root: data name and path
        :param train: load training set or test set
        """
        super(Multi_view_data, self).__init__()
        self.dataSet_name = data_Name
        self.train = train

        dataset = loadDatasets(data_Name,noise=False)
        data, label = dataset.get_data, dataset.get_label

        # 将标签值减去1：
        # label_pipeline = lambda k: k - 1
        # label = label_pipeline(label)

        for i in range(len(data)):
            data[i][data[i] == 0] += 1e-8

        # scalers = [StandardScaler() for _ in range(len(data))]
        # data = [scalers[i].fit_transform(data[i]) for i in range(len(data))]

        # # ------------------------change data type for DCCA-----------------------
        # data_dict = NumpyDataset(data, labels=label)
        # check_dataset(data_dict)

        # data_loader = get_dataloaders(data_dict, batch_size=len(label))

        # for i in range(len(data)):
        #     if np.any(np.isnan(data[i])):
        #         print(f"Data at index {i} contains NaN before modification.")
        #         data[i] = np.nan_to_num(data[i], nan=1e-8)  # 将 NaN 替换为 0

        # if any(np.any(np.isnan(data[i])) for i in range(len(data))):
        #     print("Warning: One or more datasets contain NaN values before training.")

        # # 在数据处理之后
        # for i in range(len(data)):
        #     print(
        #         f"Data {i} after NaN replacement: {np.any(np.isnan(data[i]))}, min: {np.min(data[i])}, max: {np.max(data[i])}")

        # # Caltech7_3views:[40],corel_image,EEG_dwt_wav,handwritten,mul_dermatology,mul_forest_type,mul_MSRC3,mul_SPECTF,mul_image_segmentationhandwritten:1-2/mul_image_segmentation:
        # LATENT_DIMS = int(min([data[i].shape[1] for i in range(len(data))]) / 1000)  #
        # EPOCHS = 20

        # # encoders = [architectures.Encoder(latent_dims=LATENT_DIMS, feature_size=int(data[i].shape[1])) for i in
        # #             range(len(data))]

        # # Define encoders with weight initialization
        # encoders = [architectures.Encoder(latent_dims=LATENT_DIMS, feature_size=int(data[i].shape[1])) for i in
        #             range(len(data))]


        # # %%
        # # Deep MCCA
        # # ----------
        # dcca = DCCA_EigenGame(
        #     latent_dims=LATENT_DIMS, encoders=encoders,
        # )


        # # 2. 使用Adam优化器并调整学习率
        # optimizer = optim.Adam(dcca.parameters(), lr=0.001)
        # # 3. 提前停止回调
        # early_stop_callback = EarlyStopping(
        #     monitor='val_loss',
        #     patience=3,
        #     verbose=True,
        #     mode='min'
        # )

        # # 在训练前
        # print("Training DCCA with the following data:")
        # for i in range(len(data)):
        #     print(f"Data {i} shape: {data[i].shape}")
        # # dcca.to(device)
        # # trainer = pl.Trainer(max_epochs=EPOCHS, callbacks=[early_stop_callback],gpus=1 if torch.cuda.is_available() else 0)
        # trainer = pl.Trainer(max_epochs=EPOCHS,callbacks=[early_stop_callback])
        # trainer.fit(dcca, data_loader)
        # t = dcca.transform(data_loader)
        # data=t


        for i in range(len(data)):
            if np.any(np.isnan(data[i])):
                print(f"Data at index {i} contains NaN before modification.")
                data[i] = np.nan_to_num(data[i], nan=1e-8)  # 将 NaN 替换为 0

        if any(np.any(np.isnan(data[i])) for i in range(len(data))):
            print("Warning: One or more datasets contain NaN values before training.")

        # 在数据处理之后
        for i in range(len(data)):
            print(
                f"Data {i} after NaN replacement: {np.any(np.isnan(data[i]))}, min: {np.min(data[i])}, max: {np.max(data[i])}")

        #----------------------------------分割数据（多视角）-----------------------------------------------------
        X_train, X_test = dict(), dict()
        for i in range(len(data)):
            X_train[i], X_test[i] ,y_train,y_test= sklearn.model_selection.train_test_split(data[i],
                                                                                            label,
                                                                                            train_size=0.8,
                                                                                            stratify=label,#按照y标签的类别比例，分层抽样
                                                                                            #shuffle=False,#不打乱顺序,default=True，如果分层抽样，必须TRUE（打乱数据）
                                                                                            random_state=2)#若上面for i in range(len(data)):


        # # -------------------------------------full view----------------------------------------------------------
        # data = np.concatenate(data, axis=1)
        # label_pipeline = lambda k: k - 1  # 交叉熵损失，标签数据需要从0开始，通过减1来达到修改标签数据的目的
        # label = label_pipeline(label)
        # label = np.squeeze(label)
        # #----------------------------------分割数据（full view）-----------------------------------------------------
        # X_train, X_test ,y_train,y_test= sklearn.model_selection.train_test_split(data,
        #                                                                         label,
        #                                                                         train_size=0.8,
        #                                                                         stratify=label,#按照y标签的类别比例，分层抽样
        #                                                                         #shuffle=False,#不打乱顺序,default=True，如果分层抽样，必须TRUE（打乱数据）
        #                                                                         random_state=2)#若上面打乱顺序，给定整数1则每次打乱的结果一样,default=None
        # X_train=[X_train]
        # X_test=[X_test]

        '''
        dict() 函数用于创建一个新的字典。
        '''
        self.X = dict()
        '''
        Normalize ()--自定义： 函数的作用是数据归一化，使模型更容易收敛。
        '''
        if train:  # 训练-将加载的数据进行自定义的归一化，然后赋值到X【i】字典
            for v_num in range(len(X_train)):#训练集
                self.X[v_num] = normalize(X_train[v_num])
            y = y_train#标签集
        else:  # 测试
            for v_num in range(len(X_test)):
                self.X[v_num] = normalize(X_test[v_num])
            y = y_test
        '''
        y处理
        '''
        if np.min(y) == 1:
            y = y - 1
        tmp = np.zeros(y.shape[0])  # 创造零矩阵
        y = np.reshape(y, np.shape(tmp))  # 缩小y维度：（1600，1）-》（1600，）
        self.y = y  # 赋值y

    def __getitem__(self, index):
        data = dict()
        for v_num in range(len(self.X)):
            '''
            astype：
                转换数组的数据类型。
                -----------------------------------------------------
            '''
            data[v_num] = (self.X[v_num][index]).astype(np.float32)  # 赋值-v_num：字典序号，index，第一维度
        target = self.y[index]  # 赋值
        return data, target  # 返回数据

    def __len__(self):
        return len(self.X[0])  # 返回字典X【0】长度


def normalize(x, min=1):
    '''
    MinMaxScaler:数据归一化，本质上是将数据点映射到了[0,1]区间（默认）,也可以是其他范围【min，max】，
    https://blog.csdn.net/GentleCP/article/details/109333753
    '''
    if min == 0:
        scaler = MinMaxScaler((0, 1))
    elif min==-1:  # min=-1
        scaler = MinMaxScaler((-1, 1))
    else:
        scaler = StandardScaler()

    norm_x = scaler.fit_transform(x)
    return norm_x
