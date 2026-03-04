import torch
import torch.nn as nn
import torch.nn.functional as F


# loss function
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
    label = F.one_hot(p, num_classes=c)
    A = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)

    annealing_coef = min(1, global_step / annealing_step)#取最小值

    alp = E * (1 - label) + 1
    B = annealing_coef * KL(alp, c)

    return (A + B)

def mse_loss(p, alpha, c, global_step, annealing_step=1):
    S = torch.sum(alpha, dim=1, keepdim=True)
    E = alpha - 1
    m = alpha / S
    label = F.one_hot(p, num_classes=c)
    A = torch.sum((label - m) ** 2, dim=1, keepdim=True)
    B = torch.sum(alpha * (S - alpha) / (S * S * (S + 1)), dim=1, keepdim=True)
    annealing_coef = min(1, global_step / annealing_step)
    alp = E * (1 - label) + 1
    C = annealing_coef * KL(alp, c)
    return (A + B) + C


class TMC(nn.Module):

    def __init__(self, classes, views, classifier_dims, lambda_epochs=1):
        """
        :param classes: Number of classification categories
        :param views: Number of views
        :param classifier_dims: Dimension of the classifier
        :param annealing_epoch: KL divergence annealing epoch during training
        """
        '''
        super(TMC, self).__init__():
            如果子类B和父类A，都写了init方法，class B(A)
            那么A的init方法就会被B覆盖。想调用A的init方法需要用super.__init__去调用。
        '''
        super(TMC, self).__init__()
        self.views = views
        self.classes = classes
        self.lambda_epochs = lambda_epochs
        self.Classifiers = nn.ModuleList([Classifier(classifier_dims[i], self.classes) for i in range(self.views)])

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
            alpha[0], alpha[1] = alpha1, alpha2#将参数复制到字典中
            b, S, E, u = dict(), dict(), dict(), dict()#创建多个字典
            for v in range(2):#
                S[v] = torch.sum(alpha[v], dim=1, keepdim=True)#求和，将维度1求和，并保持维度不变
                E[v] = alpha[v]-1#将所有值减一
                b[v] = E[v]/(S[v].expand(E[v].shape))#拓展维度，将维度中1拓展为E[v].shape
                u[v] = self.classes/S[v]#形成（200，1）

            '''
            torch.bmm:--矩阵相乘
            要求：input 和 mat2 必须是 3-D 张量，每个张量都包含相同数量的矩阵。
            如果input的维度是( b × n × m ) (b×n×m)，mat2维度是( b × m × p ) (b×m×p)，
            那么返回的结果out就是：( b × n × p ) (b×n×p)
            '''######
            # b^0 @ b^(0+1)
            bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))

            '''
            torch.mul:
                是矩阵a和b对应位相乘，比如a的维度是(1, 2)，b的维度是(1, 2)，返回的仍是(1, 2)的矩阵
                区别：torch.mm(a, b)是矩阵a和b矩阵相乘，比如a的维度是(1, 2)，b的维度是(2, 3)，返回的就是(1, 3)的矩阵
            '''
            # b^0 * u^1
            uv1_expand = u[1].expand(b[0].shape)#拓展维度将1变为b[0].shape
            bu = torch.mul(b[0], uv1_expand)


            # b^1 * u^0
            uv_expand = u[0].expand(b[0].shape)#拓展维度将1变为b[0].shape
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
            C = bb_sum - bb_diag#上面两个元素之差

            # calculate b^a
            b_a = (torch.mul(b[0], b[1]) + bu + ub)/((1-C).view(-1, 1).expand(b[0].shape))#torch.mul对应位相乘
            # calculate u^a
            u_a = torch.mul(u[0], u[1])/((1-C).view(-1, 1).expand(u[0].shape))

            # calculate new S
            S_a = self.classes / u_a
            # calculate new e_k
            e_a = torch.mul(b_a, S_a.expand(b_a.shape))
            alpha_a = e_a + 1
            return alpha_a

        for v in range(len(alpha)-1):#
            if v==0:
                alpha_a = DS_Combin_two(alpha[0], alpha[1])
            else:
                alpha_a = DS_Combin_two(alpha_a, alpha[v+1])
        return alpha_a

    def forward(self, X, y, global_step):
        evidence = self.infer(X)#将x【i】数据放入模型【i】中计算得到的数据
        loss = 0
        alpha = dict()


        for v_num in range(len(X)):
            alpha[v_num] = evidence[v_num] + 1
            loss += ce_loss(y, alpha[v_num], self.classes, global_step, self.lambda_epochs)#损失函数


        alpha_a = self.DS_Combin(alpha)#进行了复杂的计算
        evidence_a = alpha_a - 1
        loss += ce_loss(y, alpha_a, self.classes, global_step, self.lambda_epochs)
        loss = torch.mean(loss)#求平均
        return evidence, evidence_a, loss

    def infer(self, input):
        """
        :param input: Multi-view data
        :return: evidence of every view--返回模型计算后的数据
        """
        evidence = dict()#字典
        for v_num in range(self.views):#将X中的数据复制到evidence中
            '''
            模型[i]（A）：
                将A数据放入到模型【i】中计算，并返回计算后的结果
                例如：self.Classifiers[v_num](input[v_num])：将input[v_num]数据放入模型self.Classifiers[v_num]中进行计算
            '''
            evidence[v_num] = self.Classifiers[v_num](input[v_num])
        return evidence


class Classifier(nn.Module):
    def __init__(self, classifier_dims, classes):
        '''
         super(Classifier, self).__init__()
            如果子类B和父类A，都写了init方法，class B(A)
            那么A的init方法就会被B覆盖。想调用A的init方法需要用super.__init__去调用。
            ---------------------------------------------------------------
        n.ModuleList()
            它是一个储存不同 module，并自动将每个 module 的 parameters 添加到网络之中的容器。
        '''
        super(Classifier, self).__init__()
        self.num_layers = len(classifier_dims)
        self.fc = nn.ModuleList()

        '''
        nn.Linear
            定义一个神经网络的线性层y=w*x+b，方法签名如下
            torch.nn.Linear(in_features, # 输入的神经元个数
                            out_features, # 输出神经元个数
                            bias=True # 是否包含偏置,即b
           )
           -----------------------------------------------------------------------
        '''
        for i in range(self.num_layers-1):#在 nn.ModuleList()中添加module
            self.fc.append(nn.Linear(classifier_dims[i], classifier_dims[i+1]))

        self.fc.append(nn.Linear(classifier_dims[self.num_layers-1], classes))##在 nn.ModuleList()中添加module
        self.fc.append(nn.Softplus())#添加模型-- 近似relu函数，可以保证所有输出的值为正

    def forward(self, x):
        h = self.fc[0](x)#将x放入模型【0】中计算，将获得的结果赋值给h
        for i in range(1, len(self.fc)):#将h放入模型【i】中计算，将获得的结果赋值给h
            h = self.fc[i](h)
        return h
