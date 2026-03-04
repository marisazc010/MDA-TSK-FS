import torch
import torch.nn as nn

from .utils import reset_params


class TSK(nn.Module):

    def __init__(self, in_dim, out_dim, n_rule, antecedent, order=1, eps=1e-8, precons=None):
        super(TSK, self).__init__()#module本身初始化
        self.in_dim = in_dim
        self.out_dim = out_dim#分类数--标签的种类数
        self.n_rule = n_rule
        self.antecedent = antecedent#将定义的前件gmf存入TSK系统中
        self.precons = precons

        self.order = order
        assert self.order == 0 or self.order == 1, "Order can only be 0 or 1."
        self.eps = eps

        self.__build_model__()

    def __build_model__(self):
        if self.order == 0:
            self.cons = nn.Linear(self.n_rule, self.out_dim, bias=True)
        else:
            '''
            nn.Linear
                定义一个神经网络的线性层y=w*x+b，方法签名如下
                torch.nn.Linear(in_features, # 输入的神经元个数
                out_features, # 输出神经元个数
                bias=True # 是否包含偏置,即b
           )
           -----------------------------------------------------------------------
            '''
            self.cons = nn.Linear((self.in_dim + 1) * self.n_rule, self.out_dim)#添加一层神经元

    def reset_parameters(self):
        """
        Re-initialize all parameters, including both consequent and antecedent parts.

        :return:
        """
        reset_params(self.antecedent)
        self.cons.reset_parameters()

        if self.precons is not None:
            self.precons.reset_parameters()

    def forward(self, X, get_frs=False):
        """

        :param torch.tensor X: Input matrix with the size of :math:`[N, D]`,
            where :math:`N` is the number of samples.
        :param bool get_frs: If true, the firing levels (the output of the antecedent)
            will also be returned.

        :return: If :code:`get_frs=True`, return the TSK output :math:`Y\in \mathbb{R}^{N,C}`
            and the antecedent output :math:`U\in \mathbb{R}^{N,R}`. If :code:`get_frs=False`,
            only return the TSK output :math:`Y`.
        """
        frs = self.antecedent(X)

        if self.precons is not None:
            X = self.precons(X)

        if self.order == 0:
            cons_input = frs
        else:

            # squeeze 只能去掉维度为1的维度，如果目标维度不是1比如是2，就不可以去掉
            # unsqueeze 是在目标维度上增加一个维度unsqueeze(dim=1)：（A，B）——》（A，1，B）
            #expand：expand 只能扩展size为1的维度
            X = X.unsqueeze(dim=1).expand([X.size(0), self.n_rule, X.size(1)])  # [n_batch, n_rule, in_dim]，相当于将原来的x，拓展一个维度并将新维度赋值.
            X = X * frs.unsqueeze(dim=2)#tensor相乘：是逐元素相乘
            #view：对于一个tensor进行view操作，本质上没有占用新的内存空间，只是产生了一种对于原有tensor的新的解读方式。
            #view：把原有数据重新构建数据维度，-1的意思就是让它自己运算，
            X = X.view([X.size(0), -1])
            # torch.cat：【A，B】需要连接的两个tensor，dim代表连接的维度
            cons_input = torch.cat([X, frs], dim=1)

        output = self.cons(cons_input)
        if get_frs:
            return output, frs
        return output



