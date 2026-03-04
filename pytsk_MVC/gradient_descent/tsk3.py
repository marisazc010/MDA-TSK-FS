import torch
import torch.nn as nn

from .utils import reset_params


class TSK3(nn.Module):


    def __init__(self, classes, views, in_dims, out_dim, n_rule, antecedent, lambda_epochs=1, order=1, eps=1e-8,
                 precons=None):
        super(TSK3, self).__init__()  # module本身初始化
        self.out_dim = out_dim
        self.n_rule = n_rule
        self.antecedent = antecedent
        self.precons = precons

        self.order = order
        assert self.order == 0 or self.order == 1, "Order can only be 0 or 1."
        self.eps = eps

        # -------------------------------------------
        self.views = views
        self.classes = classes
        self.lambda_epochs = lambda_epochs



        self.in_dims = in_dims
        # ----------------------------------------

        self.__build_model__()

    def __build_model__(self):
        if self.order == 0:
            self.cons = nn.Linear(self.n_rule, self.out_dim, bias=True)
        else:

            # -------------------------------------------
            self.cons = nn.ModuleList(
                [cons(self.in_dims[i], self.classes, self.antecedent[i], self.n_rule) for i in range(self.views)])
            # ----------------------------------------

    def reset_parameters(self):

        for i in range(self.views):
            reset_params(self.antecedent[i])
            t = self.cons[i].fc[1]
            self.cons[i].fc[1].reset_parameters()

        if self.precons is not None:
            for i in range(self.views):
                self.precons[i].reset_parameters()

    def forward(self, inputs, get_frs=False):

        # ------------------计算前件-------------------------------------

        frs = dict()
        for i in range(len(inputs)):
            # print(f"Before Mamba, input shape for view {i}: {inputs[i].shape}")
            frs[i] = self.antecedent[i](inputs[i])


        # -------------------------------------------------------------

        X = inputs.copy()
        if self.precons is not None:
            for i in range(self.views):
                X[i] = self.precons[i].to('cuda:0')(X[i])

        if self.order == 0:
            cons_input = frs
        else:  # 准备数据--计算后件

            # squeeze 只能去掉维度为1的维度，如果目标维度不是1比如是2，就不可以去掉
            # unsqueeze 是在目标维度上增加一个维度unsqueeze(dim=1)：（A，B）——》（A，1，B）
            # expand：expand 只能扩展size为1的维度
            cons_input = dict()
            for i in range(len(X)):
                X[i] = X[i].unsqueeze(dim=1).expand(
                    [X[i].size(0), self.n_rule, X[i].size(1)])  # [n_batch, n_rule, in_dim]，相当于将原来的x，拓展一个维度并将新维度赋值.
                X[i] = X[i] * frs[i].unsqueeze(dim=2)  # tensor相乘：是逐元素相乘
                # view：对于一个tensor进行view操作，本质上没有占用新的内存空间，只是产生了一种对于原有tensor的新的解读方式。
                # view：把原有数据重新构建数据维度，-1的意思就是让它自己运算，
                X[i] = X[i].view([X[i].size(0), -1])
                # torch.cat：【A，B】需要连接的两个tensor，dim代表连接的维度
                cons_input[i] = torch.cat([X[i], frs[i]], dim=1)
        # ---------------计算后件--------------------------
        output = dict()

        output = self.infer(cons_input)

        if get_frs:
            return output, frs
        return output

    def infer(self, input):
        """
        :param input: Multi-view data
        :return: evidence of every view--返回模型计算后的数据
        """
        evidence = dict()  # 字典
        for v_num in range(self.views):  # 将X中的数据复制到evidence中

            evidence[v_num] = self.cons[v_num](input[v_num])
        return evidence


class cons(nn.Module):
    def __init__(self, in_dims, classes, antecedent, n_rule):

        super(cons, self).__init__()

        print("tsk3中in_dims")
        print(in_dims)
        print(type(in_dims))
        # in_dims = [in_dims]

        self.num_layers = len(in_dims)
        self.fc = nn.ModuleList()


        for i in range(self.num_layers - 1):  # 在 nn.ModuleList()中添加module
            self.fc.append(nn.Linear(in_dims[i], in_dims[i + 1]))

        self.fc.append(antecedent)  ##
        self.fc.append(nn.Linear(in_dims[self.num_layers - 1] * n_rule + n_rule, classes))  ##在 nn.ModuleList()中添加module
        self.fc.append(nn.Softplus())  # 添加模型-- 近似relu函数，可以保证所有输出的值为正

    def forward(self, x):


        h = self.fc[1](x)  # 将x放入模型【0】中计算，将获得的结果赋值给h，

        for i in range(2, len(self.fc)):  # 将h放入模型【i】中计算，将获得的结果赋值给h
            h = self.fc[i](h)

        return h



