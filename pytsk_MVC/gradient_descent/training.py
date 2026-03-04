import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scipy.special import softmax
from torch.utils.data import DataLoader

from .utils import NumpyDataLoader

# loss function
#--------------------------------------tsk中地UR loss---------------------------------------------------------------------------
def ur_loss(frs, tau=0.5):
    """

    The uniform regularization (UR) proposed by Cui et al. [3].
    UR loss is computed as :math:`\ell_{UR} = \sum_{r=1}^R (\frac{1}{N}\sum_{n=1}^N f_{n,r} - \tau)^2`,
    where :math:`f_{n,r}` represents the firing level of the :math:`n`-th sample on the :math:`r`-th rule.

    :param torch.tensor frs: The firing levels (output of the antecedent) with the size of :math:`[N, R]`,
    where :math:`N` is the number of samples, :math:`R` is the number of ruels.
    :param float tau: The expectation :math:`\tau` of the average firing level for each rule. For a
        :math:`C`-class classification problem, we recommend setting :math:`\tau` to :math:`1/C`,
        for a regression problem, :math:`\tau` can be set as :math:`0.5`.
    :return: A scale value, representing the UR loss.


    """
    return ((torch.mean(frs, dim=0) - tau) ** 2).sum()

## ------------------------------------------TMC中的loss function----------------------------------
def KL(alpha, c):
    beta = torch.ones((1, c)).cuda()#创建1-tensor，用gpu计算
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)#在某维度求和，并保持整体维度不变
    S_beta = torch.sum(beta, dim=1, keepdim=True)

    '''
    torch.lgamma：
        一种计算公式
        https://pytorch.org/docs/stable/generated/torch.lgamma.html
    '''
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)

    '''
    torch.digamma:
        计算输入的 gamma 函数的对数的导数。
        https://pytorch.org/docs/stable/special.html#torch.special.digamma
    '''
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)

    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl


def ce_loss(p, alpha, c, global_step, annealing_step):#交叉熵
    S = torch.sum(alpha, dim=1, keepdim=True)#对输入的tensor数据的某一维度求和，keepdim=True保持求和后维度不变
    E = alpha - 1
    '''
    F.one_hot:
        独热编码
        https://blog.csdn.net/qq_43760191/article/details/121778553
        ----------------------------------------------------------------------------------
    torch.digamma:
        计算输入的 gamma 函数的对数的导数。
        https://pytorch.org/docs/stable/special.html#torch.special.digamma
    '''
    label = torch.nn.functional.one_hot(p, num_classes=c)
    A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    annealing_coef = min(1, global_step / annealing_step)#取最小值

    alp = E * (1 - label) + 1
    B = annealing_coef * KL(alp, c)

    return (A + B)

class Wrapper:
    """

    This class provide a training framework for beginners to train their fuzzy neural networks.

    param torch.nn.Module model: The pre-defined TSK model.
    param torch.Optimizer optimizer: Pytorch optimizer.
    :param torch.nn._Loss: Pytorch loss. For example, :code:`torch.nn.CrossEntropyLoss()` for classification tasks,
        and :code:`torch.nn.MSELoss()` for regression tasks.
    :param int batch_size: Batch size during training & prediction.分支大小
    :param int epochs: Training epochs.训练阶段
    :param [Callback] callbacks: List of callbacks.回归列表
    :param str label_type: Label type, "c" or "r", when :code:`label_type="c"`, label's dtype will be changed to
        "int64", when :code:`label_type="r"`, label's dtype will be changed to "float32".

    Examples
    --------
    >>> from pytsk.gradient_descent import antecedent_init_center, AntecedentGMF, TSK, EarlyStoppingACC, EvaluateAcc, Wrapper
    >>> from sklearn.model_selection import train_test_split
    >>> from sklearn.metrics import accuracy_score
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.preprocessing import StandardScaler
    >>> from torch.optim import AdamW
    >>> import torch.nn as nn
    >>> # ----------------- define data -----------------
    >>> X, y = make_classification(random_state=0)
    >>> x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
    >>> ss = StandardScaler()
    >>> x_train = ss.fit_transform(x_train)
    >>> x_test = ss.transform(x_test)
    >>> # ----------------- define TSK model -----------------
    >>> n_rule = 10  # define number of rules
    >>> n_class = 2  # define output dimension
    >>> order = 1  # first-order TSK is used
    >>> consbn = True  # consbn tech is used
    >>> weight_decay = 1e-8  # weight decay for pytorch optimizer
    >>> lr = 0.01  # learning rate for pytorch optimizer
    >>> init_center = antecedent_init_center(x_train, y_train, n_rule=n_rule)  # obtain the initial antecedent center
    >>> gmf = AntecedentGMF(in_dim=x_train.shape[1], n_rule=n_rule, high_dim=True, init_center=init_center)  # define antecedent
    >>>  model = TSK(in_dim=x_train.shape[1], out_dim=n_class, n_rule=n_rule, antecedent=gmf, order=order, consbn=consbn)  # define TSK
    >>> # ----------------- define optimizers -----------------
    >>> ante_param, other_param = [], []
    >>> for n, p in model.named_parameters():
    >>>     if "center" in n or "sigma" in n:
    >>>         ante_param.append(p)
    >>>     else:
    >>>         other_param.append(p)
    >>> optimizer = AdamW(
    >>>     [{'params': ante_param, "weight_decay": 0},  # antecedent parameters usually don't need weight_decay
    >>>     {'params': other_param, "weight_decay": weight_decay},],
    >>>     lr=lr
    >>> )
    >>> # ----------------- split 20% data for earlystopping -----------------
    >>> x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2)
    >>> # ----------------- define the earlystopping callback -----------------
    >>> EACC = EarlyStoppingACC(x_val, y_val, verbose=1, patience=40, save_path="tmp.pkl")  # Earlystopping
    >>> TACC = EvaluateAcc(x_test, y_test, verbose=1)  # Check test acc during training
    >>> # ----------------- train model -----------------
    >>> wrapper = Wrapper(model, optimizer=optimizer, criterion=nn.CrossEntropyLoss(),
    >>>               epochs=300, callbacks=[EACC, TACC], ur=0, ur_tau=1/n_class)  # define training wrapper, ur weight is set to 0
    >>> wrapper.fit(x_train, y_train)  # fit
    >>> wrapper.load("tmp.pkl")  # load best model saved by EarlyStoppingACC callback
    >>> y_pred = wrapper.predict(x_test).argmax(axis=1)  # predict, argmax for extracting classfication label
    >>> print("[TSK] ACC: {:.4f}".format(accuracy_score(y_test, y_pred)))  # print ACC
    """
    def __init__(self, model, optimizer, criterion,
                 batch_size, epochs=1, callbacks=None, label_type="c",
                 device="cuda:0", reset_param=True, ur=0, ur_tau=0.5, **kwargs):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device#设置使用gpu or cpu
        self.model.to(self.device)
        self.label_type = label_type



        self.ur = ur
        self.ur_tau = ur_tau

        if callbacks is None:
            self.callbacks = []
        elif isinstance(callbacks, list):#isinstance() 函数来判断一个对象是否是一个已知的类型
            self.callbacks = callbacks
        else:
            raise ValueError("callback must be a Callback object")
        self.reset_param = reset_param
        if self.reset_param:
            self.model.reset_parameters()#重新设置参数
        self.cur_batch = 0
        self.cur_epoch = 0

        self.kwargs = kwargs

    def DS_Combin(self, alpha):
        """
        :param alpha: All Dirichlet distribution parameters.
        :return: Combined Dirichlet distribution parameters.
        """
        def DS_Combin_two(alpha1, alpha2):
            """
            :param alpha1: Dirichlet distribution parameters of view 1
            :param alpha2: Dirichlet distribution parameters of view 2
            :return: Combined Dirichlet distribution parameters
            """
            alpha = dict()#字典
            alpha[0], alpha[1] = alpha1, alpha2#赋值
            b, S, E, u = dict(), dict(), dict(), dict()#字典
            for v in range(2):#
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)#求和，将维度1求和，并保持维度不变
                E[v] = alpha[v]-1#将所有值减一
                b[v] = E[v]/(S[v].expand(E[v].shape))#拓展维度，将维度中1拓展为E[v].shape
                u[v] = self.model.classes/S[v]#形成（200，1）

            '''
            torch.bmm:--矩阵相乘
            要求：input 和 mat2 必须是 3-D 张量，每个张量都包含相同数量的矩阵。
            如果input的维度是( b × n × m ) (b×n×m)，mat2维度是( b × m × p ) (b×m×p)，
            那么返回的结果out就是：( b × n × p ) (b×n×p)
            '''
            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, self.model.classes, 1), b[1].view(-1, 1, self.model.classes))

            '''
            torch.mul:
                是矩阵a和b对应位相乘，比如a的维度是(1, 2)，b的维度是(1, 2)，返回的仍是(1, 2)的矩阵
                区别：torch.mm(a, b)是矩阵a和b矩阵相乘，比如a的维度是(1, 2)，b的维度是(2, 3)，返回的就是(1, 3)的矩阵
            '''
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)#拓展维度值为1
            bu = torch.mul(b[0], uv1_expand)


            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)#拓展维度值为一
            ub = torch.mul(b[1], uv_expand)#矩阵a和b对应位相乘，非矩阵相乘

            '''
            torch.diagonal() 
                对于二维张量就是取对角线元素
                对于三维张量，比如（6，m,  n）
                torch.diagonal(tensor, dim1=-2, dim2=-1) 代表分别取6个m*n张量的对角线元素。
            '''
            # calculate C
            bb_sum = torch.sum(bb, dim=(1, 2), out=None)#将维度求和（200，10，10）-》（200，）
            bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)#取三维张量的对角线元素，并求和（200，10）-》（200，）
            C = bb_sum - bb_diag

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub)/((1-C).view(-1, 1).expand(b[0].shape))#torch.mul对应位相乘
            # calculate u^a
            u_a = torch.mul(u[0], u[1])/((1-C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = self.model.classes / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a

        if(len(alpha)==1):
            return alpha[0]
        for v in range(len(alpha)-1):#
            if v==0:
                alpha_a = DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a = DS_Combin_two(alpha_a, alpha[v+1])
        return alpha_a

    def train_on_batch(self, input, target,global_step):
        """

        Define how to update a model with one batch of data.
        This method can be overwrite for custom training strategy.

        :param torch.tensor input: Feature matrix with the size of :math:`[N,D]`,
            :math:`N` is the number of samples, :math:`D` is the input dimension.
        :param torch.tensor target: Target matrix with the size of :math:`[N,C]`,
            :math:`C` is the output dimension.

        """
        # update model once
        target=target.to(self.device)
        for i in range(len(input)):
            input[i] = input[i].to(self.device)#设置训练设备
        #--------------------------------model训练--------------------------------------------------------
        outputs, frs = self.model(input, get_frs=True)
        #--------------------------------loss损失函数-----------------------------------------------
        loss = 0
        alpha = dict()
        ur_loss_value=dict()
        self.cur_epoch=global_step
        for v_num in range(len(input)):
            alpha[v_num] = outputs[v_num] + 1
            loss += ce_loss(target, alpha[v_num], self.model.out_dim, global_step, self.model.lambda_epochs)#损失函数
            # ----------------------------------TSK的UR-----------------------------------
            # if self.ur > 0:
            #     ur_loss_value[v_num] = ur_loss(frs[v_num], self.ur_tau)
            #     loss += self.criterion(outputs[v_num], target) + self.ur * ur_loss_value[v_num]
            # else:
            #     loss += self.criterion(outputs[v_num], target)

        alpha_a = self.DS_Combin(alpha)  # 进行了复杂的计算
        evidence_a = alpha_a - 1
        loss += ce_loss(target, alpha_a, self.model.classes, global_step, self.model.lambda_epochs)
        loss = torch.mean(loss)  # 求平均


        # if self.ur > 0:
        #     ur_loss_value = ur_loss(frs, self.ur_tau)
        #     loss = self.criterion(outputs, target) + self.ur * ur_loss_value
        # else:
        #     loss = self.criterion(outputs, target)
        '''
        optimizer.zero_grad()
                意思是把梯度置零,把loss关于weight的导数变成0.
                当网络参量进行反馈时，梯度是被积累的而不是被替换掉；
                但是在每一个batch时毫无疑问并不需要将两个batch的梯度混合起来累积，
                因此这里就需要每个batch设置一遍zero_grad 了
        '''
        self.optimizer.zero_grad()
        loss.backward()## 反向传播，计算当前梯度；
        self.optimizer.step()##根据梯度更新网络参数

        _, preds = torch.max(alpha_a, 1)
        acc = (preds == target).float().mean().item()

        return loss.item(), acc


        preds_list = []
        for v_num in range(len(outputs)):
            out = outputs[v_num]  # Tensor [batch_size, n_class]
            _, pred = torch.max(out, 1)
            preds_list.append(pred)

        # alpha_a 已经是融合后的输出，Tensor [batch_size, n_class]
        _, preds = torch.max(alpha_a, 1)
        acc = (preds == target).float().mean().item()

        # if not hasattr(self, "epoch_loss"):
        #     self.epoch_loss = 0
        #     self.epoch_acc = 0
        #     self.batch_count = 0



    def fit(self, X, y):
        """

        Train the :code:`model` with numpy array.

        :param numpy.array X: Feature matrix :math:`X` with the size of :math:`[N, D]`.
        :param numpy.array y: Label matrix :math:`Y` with the size of :math:`[N, C]`,
            for classification task, :math:`C=1`, for regression task, :math:`C` is the
            number of the output dimension of :code:`model`.

        """
        for i in range(len(X)):
            X[i] = X[i].astype("float32")
        if self.label_type == "c":
            y = y.astype("int64")
        elif self.label_type == "r":
            y = y.astype("float32")
        else:
            raise ValueError("label_type can only be \"c\" or \"r\"!")
        '''
        DataLoader
        就是数据加载器，结合了数据集和取样器，并且可以提供多个线程处理数据集。
        在训练模型时使用到此函数，用来把训练数据分成多个小组，此函数每次抛出一组数据。直至把所有的数据都抛出。就是做一个数据的初始化。
        batch_size:分支数（分成的小组个数）
        shuffle=True：表示在每个epoch重新打乱洗牌
        num_workers (python:int, optional) – 是否多进程读取数据（默认为０);
        drop_last (bool, optional) – 当样本数不能被batchsize整除时，最后一批数据是否舍弃（default: False)
        '''
        train_loader = DataLoader(
            NumpyDataLoader(X, y),#将 numpy 数组转换为数据加载器
            batch_size=self.batch_size,
            shuffle=self.kwargs.get("shuffle", True),
            num_workers=self.kwargs.get("num_workers", 0),
            drop_last=self.kwargs.get("drop_last", True if self.batch_size < X[0].shape[0] else False),
        )



        self.fit_loader(train_loader)
        return self

    def fit_loader(self, train_loader):
        """

        Train the :code:`model` with user-defined pytorch dataloader.使用用户定义的 pytorch 数据加载器训练。

        :param torch.utils.data.DataLoader train_loader: Data loader, the
            output of the loader should be corresponding to the inputs of :func:`train_on_batch <train_on_batch>`.
            For example, if dataloader has two output, then :func:`train_on_batch <train_on_batch>`
            should also have two inputs.

        """
        self.stop_training = False
        for e in range(self.epochs):
            self.cur_epoch = e#当前迭代次数
            self.epoch_loss = 0
            self.epoch_acc = 0
            self.batch_count = 0
            self.__run_callbacks__("on_epoch_begin")
            #-----------------------------TMC训练部分------------------------------------
            '''
                     model.train()
                        就告诉了 BN 层，对之后输入的每个 batch 独立计算其均值和方差，BN 层的参数是在不断变化的。
                        告诉 Dropout 层，你下面应该遮住一神经元
                        -------------------------------------------------------------------------------
                    '''
            # self.model.train()
            # loss_meter = AverageMeter()  # Computes and stores the average and current value
            #-------------------------------------------------------------
            for batch_idx, inputs in enumerate(train_loader):
                self.__run_callbacks__("on_batch_begin")  #
                '''
                    model.train()
                    就告诉了 BN 层，对之后输入的每个 batch 独立计算其均值和方差，BN 层的参数是在不断变化的。
                    告诉 Dropout 层，你下面应该遮住一神经元
                    -------------------------------------------------------------------------------
                '''
                self.model.train()

                # self.train_on_batch(inputs[0], inputs[1], e)  # 自定义的训练策略

                batch_loss, batch_acc = self.train_on_batch(inputs[0], inputs[1],self.cur_epoch)  # 自定义的训练策略
                self.epoch_loss += batch_loss
                self.epoch_acc += batch_acc
                self.batch_count += 1



                self.__run_callbacks__("on_batch_end")
                self.cur_batch += 1

            self.epoch_loss /= self.batch_count
            self.epoch_acc /= self.batch_count


            self.__run_callbacks__("on_epoch_end")



            if self.stop_training:
                break

        return self

    def predict(self, X,y,global_step):
        """

        Get the prediction of the model.

        :param global_step:
        :param numpy.array X: Feature matrix :math:`X` with the size of :math:`[N, D]`.
        :param y: Not used.
        :return: Prediction matrix :math:`\hat{Y}` with the size of :math:`[N, C]`,
            :math:`C` is the output dimension of the :code:`model`.输出预测的标签y

        """
        for i in range(len(X)):
            X[i] = X[i].astype("float32")
        if self.label_type == "c":
            y = y.astype("int64")
        elif self.label_type == "r":
            y = y.astype("float32")
        else:
            raise ValueError("label_type can only be \"c\" or \"r\"!")
        test_loader = DataLoader(
            NumpyDataLoader(X,y),
            batch_size=self.batch_size,#分支数（分成的小组个数）
            shuffle=False,#表示在每个epoch不重新打乱洗牌
            num_workers=self.kwargs.get("num_workers", 0),# 是否多进程读取数据（默认为０)
            drop_last=False#当样本数不能被batchsize整除时，最后一批数据是否舍弃（default: False)
        )

        Class_preds =[]#用来村类别预测
        loss_meter = AverageMeter()#用来计算loss的平均值
        #----【遍历数据】：将数据分为X个200小组，遍历X次-----------------------------------
        for batch_idx, (inputs,target) in enumerate(test_loader):
            self.model.eval()#告诉BN层不要再变，Dropout层别遮挡当神经元
            for i in range(len(inputs)):
                inputs[i] = inputs[i].to(self.device)  # inputs[0]:字典---设置训练设备

            # --------------------------------model预测--------------------------------------------------------
            outputs = self.model(inputs)#inputs[0]:字典--多视图数据
            # --------------------------------loss损失函数-----------------------------------------------
            loss = 0
            alpha = dict()
            target = target.to(self.device)
            for v_num in range(len(inputs)):
                alpha[v_num] = outputs[v_num] + 1
                loss += ce_loss(target, alpha[v_num], self.model.out_dim, global_step, self.model.lambda_epochs)  # 损失函数

            alpha_a = self.DS_Combin(alpha)  # 进行了复杂的计算--从6个视图结合--》》变为一个视图数据
            evidence_a = alpha_a - 1
            loss += ce_loss(target, alpha_a, self.model.classes, global_step, self.model.lambda_epochs)
            loss = torch.mean(loss)  # 求平均
            #----------------挑【evidence_a.data】中【维度为1】最大值作为类别的确定条件-----------------------------------
            _, predicted = torch.max(evidence_a.data, 1)  # 返回输入张量维度为1中的元素最大值。

            #------------------------------TMC 计算正确数量，本函数就能计算正确率--------------------------------------
            # correct_num += (predicted == target).sum().item()  # 记录正确的次数
            loss_meter.update(loss.item())

            #--------------------------TSk 将预测结果存起来--给上级函数计算正确率----------------------------------------------
            '''
            detach().cpu().numpy():
                阻断反向传播（因为这里是测试）-将数据从GPU转向CPU-tensor变量转numpy
                解释：https://blog.csdn.net/weixin_38424903/article/details/107649436
            '''
            predicted =predicted.detach().cpu().numpy()
            Class_preds.append(predicted)#将小组(每个小组200个样本数)的训练后数据存进对应列表（对应视图）中

        '''
        -----结束循环后，获得X个分支预测类别的list，将list合并成一个总和预测数据----------------------------------------
        numpy.concatenate((a1,a2,...), axis=0)
            函数。能够一次完成多个数组的拼接
            https://www.cnblogs.com/shueixue/p/10953699.html
        '''
        return np.concatenate(Class_preds, axis=0),loss_meter.avg

    def predict_proba(self, X, y=None):
        """

        For classification problem only, need :code:`label_type="c"`, return the prediction after softmax.

        :param numpy.array X: Feature matrix :math:`X` with the size of :math:`[N, D]`.
        :param y: Not used.
        :return: Prediction matrix :math:`\hat{Y}` with the size of :math:`[N, C]`,
            :math:`C` is the output dimension of the :code:`model`.

        """
        if self.label_type == "r":
            raise ValueError("predict_proba can only be used when label_type=\"c\"")
        y_preds = self.predict(X)
        return softmax(y_preds, axis=1)

    def __run_callbacks__(self, func_name):
        for cb in self.callbacks:
            getattr(cb, func_name)(self)#getattr() 函数用于返回一个对象属性值

    def save(self, path):
        """

        Save model.

        :param str path: Model save path.
        """
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        """

        Load model.

        :param str path: Model save path.
        """
        self.model.load_state_dict(torch.load(path))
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
