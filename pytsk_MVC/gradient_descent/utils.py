import torch

import numpy as np
def check_tensor(tensor, dtype):
    """
    Convert :code:`tensor` into a :code:`dtype` torch.Tensor.

    :param numpy.array/torch.tensor tensor: Input data.
    :param str dtype: PyTorch dtype string.
    :return: A :code:`dtype` torch.Tensor.
    """
    return torch.tensor(tensor, dtype=dtype)


def reset_params(model):
    """
    Reset all parameters in :code:`model`.
    :param torch.nn.Module model: Pytorch model.
    """
    '''
    hasattr() 
        函数用于判断对象是否包含对应的属性
    '''
    if hasattr(model, "reset_parameters"):
        model.reset_parameters()
    else:
        '''
        for layer in model.children():
            再模型中的操作中遍历Sequential(
            (0): AntecedentGMF()
            (1): LayerNorm((4,), eps=1e-05, elementwise_affine=True)
            (2): ReLU())
        '''
        for layer in model.children():
            reset_params(layer)




class NumpyDataLoader:
    """

    Convert numpy arrays into a dataloader.

    :param numpy.array *inputs: Numpy arrays.
    系列解释：https://cloud.tencent.com/developer/article/2072266#:~:text=dataloader%20%E5%8F%82%E6%95%B0%EF%BC%9A%20dataset%EF%BC%9A%E4%BC%A0%E5%85%A5%E7%9A%84%E6%95%B0%E6%8D%AE%20shuffle%20%3D%20True%3A%E6%98%AF%E5%90%A6%E6%89%93%E4%B9%B1%E6%95%B0%E6%8D%AE%20collate_fn%20%EF%BC%9A%E4%BD%BF%E7%94%A8%E8%BF%99%E4%B8%AA%E5%8F%82%E6%95%B0%E5%8F%AF%E4%BB%A5%E8%87%AA%E5%B7%B1%E6%93%8D%E4%BD%9C%E6%AF%8F%E4%B8%AAbatch%E7%9A%84%E6%95%B0%E6%8D%AE,DataLoader%28dataset%2C%20batch_size%20%3D%202%2C%20shuffle%20%3DTrue%2Ccollate_fn%20%3D%20mycollate%29

    """
    def __init__(self, *inputs):
        self.inputs = inputs
        self.n_inputs = len(inputs)

    def __len__(self):
        return self.inputs[0][0].shape[0]  # 返回这个数据集一共有多少个item----样本数

    def __getitem__(self, item):
        data = dict()
        for v_num in range(len(self.inputs[0])):
            data[v_num] = (self.inputs[0][v_num][item]).astype(np.float32)  # 赋值-v_num：字典序号，index，第一维度
        if self.n_inputs > 1:# 赋值
            target = self.inputs[1][item]
            return data,target
        else:
            return data
