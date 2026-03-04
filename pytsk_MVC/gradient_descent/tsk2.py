#
# import torch
# import torch.nn as nn
#
# from .utils import reset_params
#
#
#
# class TSK2(nn.Module):
#     """
#
#     Parent: :code:torch.nn.Module
#
#     This module define the consequent part of the TSK model and combines it with a pre-defined
#     antecedent module. The input of this module is the raw feature matrix, and output
#     the final prediction of a TSK model.
#
#
#     param int in_dim: Number of features :math:D
#     param int out_dim: Number of output dimension :math:C.
#     param int n_rule: Number of rules :math:R, must equal to the :code:n_rule of
#         the :code:Antecedent().
#     param torch.Module antecedent: An antecedent module, whose output dimension
#             should be equal to the number of rules :math:R.
#     param int order: 0 or 1. The order of TSK. If 0, zero-oder TSK, else, first-order TSK.
#     param float eps: A constant（常数） to avoid the division zero error（除零误差）.
#     param torch.nn.Module consbn: If none, the raw feature will be used as the consequent input;
#         If a pytorch module, then the consequent input will be the output of the given module.
#         If you wish to use the BN technique we mentioned in
#         Models & Technique <../models.html#batch-normalization>_,  you can set
#         :code:precons=nn.BatchNorm1d(in_dim).
#     """
#     def __init__(self,classes, views, in_dims, out_dim, n_rule, antecedent,lambda_epochs=1, order=1, eps=1e-8, precons=None):
#         super(TSK2, self).__init__()#module本身初始化
#         self.out_dim = out_dim
#         self.n_rule = n_rule
#         self.antecedent = antecedent
#         self.precons = precons
#
#         self.order = order
#         assert self.order == 0 or self.order == 1, "Order can only be 0 or 1."
#         self.eps = eps
#
#         # -------------------------------------------
#         self.views = views
#         self.classes = classes
#         self.lambda_epochs = lambda_epochs
#
#         self.mamba = Mamba(d_model=n_rule, d_state=16, d_conv=2, expand=1)
#
#         self.in_dims=in_dims
#         # ----------------------------------------
#
#         self.__build_model__()
#
#     def __build_model__(self):
#         if self.order == 0:
#             self.cons = nn.Linear(self.n_rule, self.out_dim, bias=True)
#         else:
#             '''
#             nn.Linear
#                 定义一个神经网络的线性层y=w*x+b，方法签名如下
#                 torch.nn.Linear(in_features, # 输入的神经元个数
#                 out_features, # 输出神经元个数
#                 bias=True # 是否包含偏置,即b
#            )
#            -----------------------------------------------------------------------
#             '''
#             # -------------------------------------------
#             self.cons = nn.ModuleList(
#                 [cons(self.in_dims[i], self.classes, self.antecedent[i],self.n_rule) for i in range(self.views)])
#             # ----------------------------------------
#
#     def reset_parameters(self):
#         """
#         Re-initialize all parameters, including both consequent and antecedent parts.
#
#         :return:
#         """
#         for i in range(self.views):
#             reset_params(self.antecedent[i])
#             t= self.cons[i].fc[1]
#             self.cons[i].fc[1].reset_parameters()
#
#         if self.precons is not None:
#             for i in range(self.views):
#                 self.precons[i].reset_parameters()
#
#     def forward(self, inputs, get_frs=False):
#         """
#
#         :param torch.tensor X: Input matrix with the size of :math:[N, D],
#             where :math:N is the number of samples.
#         :param bool get_frs: If true, the firing levels (the output of the antecedent)
#             will also be returned.
#
#         :return: If :code:get_frs=True, return the TSK output :math:Y\in \mathbb{R}^{N,C}
#             and the antecedent output :math:U\in \mathbb{R}^{N,R}. If :code:get_frs=False,
#             only return the TSK output :math:Y.
#         """
#         #------------------计算前件-------------------------------------
#
#
#         frs = dict()
#         for i in range(len(inputs)):
#             # print(f"Before Mamba, input shape for view {i}: {inputs[i].shape}")
#             frs[i] = self.antecedent[i](inputs[i])
#             # print(f"After antecedent, firing levels for view {i}: {frs[i].shape}")
#
#             # Apply Mamba
#             frs[i] = self.mamba(frs[i].unsqueeze(1)).squeeze(1)
#             # print(f"After Mamba, firing levels for view {i}: {frs[i].shape}")
#
#
#         #-------------------------------------------------------------
#         '''
#         input是【字典】类型的形参，字典随着形参的改变而发生改变-字典都是地址
#         其他实参随形参改变而改变的问题：https://blog.csdn.net/qq_52852138/article/details/123286526
#         解决：【字典、列表】使用.copy()方法复制列表或字典即可，创建副本，使得【形参】就不会指向【实参】的地址
#         '''
#         X = inputs.copy()
#         if self.precons is not None:
#             for i in range(self.views):
#                 X[i] = self.precons[i].to('cuda:0')(X[i])
#
#         if self.order == 0:
#             cons_input = frs
#         else:#准备数据--计算后件
#
#             # squeeze 只能去掉维度为1的维度，如果目标维度不是1比如是2，就不可以去掉
#             # unsqueeze 是在目标维度上增加一个维度unsqueeze(dim=1)：（A，B）——》（A，1，B）
#             #expand：expand 只能扩展size为1的维度
#             cons_input = dict()
#             for i in range(len(X)):
#                 X[i] = X[i].unsqueeze(dim=1).expand([X[i].size(0), self.n_rule, X[i].size(1)])  # [n_batch, n_rule, in_dim]，相当于将原来的x，拓展一个维度并将新维度赋值.
#                 X[i] = X[i] * frs[i].unsqueeze(dim=2)#tensor相乘：是逐元素相乘
#                 #view：对于一个tensor进行view操作，本质上没有占用新的内存空间，只是产生了一种对于原有tensor的新的解读方式。
#                 #view：把原有数据重新构建数据维度，-1的意思就是让它自己运算，
#                 X[i] = X[i].view([X[i].size(0), -1])
#                 # torch.cat：【A，B】需要连接的两个tensor，dim代表连接的维度
#                 cons_input[i] = torch.cat([X[i], frs[i]], dim=1)
#         #---------------计算后件--------------------------
#         output = dict()
#
#
#
#
#         output = self.infer(cons_input)
#
#         if get_frs:
#             return output, frs
#         return output
#
#     def infer(self, input):
#         """
#         :param input: Multi-view data
#         :return: evidence of every view--返回模型计算后的数据
#         """
#         evidence = dict()#字典
#         for v_num in range(self.views):#将X中的数据复制到evidence中
#             '''
#             模型[i]（A）：
#                 将A数据放入到模型【i】中计算，并返回计算后的结果
#                 例如：self.Classifiers[v_num](input[v_num])：将input[v_num]数据放入模型self.Classifiers[v_num]中进行计算
#             '''
#             evidence[v_num] = self.cons[v_num](input[v_num])
#         return evidence
#
# class cons(nn.Module):
#     def __init__(self, in_dims, classes,antecedent,n_rule):
#         '''
#          super(Classifier, self).__init__()
#             如果子类B和父类A，都写了init方法，class B(A)
#             那么A的init方法就会被B覆盖。想调用A的init方法需要用super.__init__去调用。
#             ---------------------------------------------------------------
#         n.ModuleList()
#             它是一个储存不同 module，并自动将每个 module 的 parameters 添加到网络之中的容器。
#         '''
#         super(cons, self).__init__()
#
#         print("tsk2中in_dims")
#         print(in_dims)
#         print(type(in_dims))
#         # in_dims = [in_dims]
#
#         self.num_layers = len(in_dims)
#         self.fc = nn.ModuleList()
#
#         '''
#         nn.Linear
#             定义一个神经网络的线性层y=w*x+b，方法签名如下
#             torch.nn.Linear(in_features, # 输入的神经元个数
#                             out_features, # 输出神经元个数
#                             bias=True # 是否包含偏置,即b
#            )
#            -----------------------------------------------------------------------
#         '''
#         for i in range(self.num_layers-1):#在 nn.ModuleList()中添加module
#             self.fc.append(nn.Linear(in_dims[i], in_dims[i+1]))
#
#
#         self.d_model = None
#         self.mamba = None
#         self.norm = None
#         self.dropout = nn.Dropout(p=0.2)  # 适当的 dropout
#
#         self.fc.append(antecedent)##
#         self.fc.append(nn.Linear(in_dims[self.num_layers-1]*n_rule+n_rule, classes))##在 nn.ModuleList()中添加module
#         self.fc.append(nn.Softplus())#添加模型-- 近似relu函数，可以保证所有输出的值为正
#
#
#
#
#     def forward(self, x):
#         '''
#                 nn.Linear
#                     定义一个神经网络的线性层y=w*x+b，方法签名如下
#                     torch.nn.Linear(in_features, # 输入的神经元个数---输入数据第2维度数字必须与这个相匹配
#                                     out_features, # 输出神经元个数
#                                     bias=True # 是否包含偏置,即b
#                    )
#                    -----------------------------------------------------------------------
#                 '''
#
#         h = self.fc[1](x)#将x放入模型【0】中计算，将获得的结果赋值给h，
#
#         device = h.device  # 获取 h 当前设备（可能是 cuda:0）
#         if self.mamba is None:  # 第一次 forward 时初始化 Mamba
#             self.d_model = h.shape[-1]  # 动态获取 d_model
#             self.mamba = Mamba(
#                 d_model=self.d_model,
#                 d_state=16,
#                 d_conv=2,
#                 expand=1
#             ).to(device)  # **确保 Mamba 在和 h 相同的设备**
#
#             self.norm = nn.LayerNorm(self.d_model).to(device)  # 归一化层也要放到同一设备
#
#         h_mamba = self.mamba(h.unsqueeze(1)).squeeze(1)
#
#         h_mamba = self.norm(h_mamba)
#         h_mamba = self.dropout(h_mamba)
#         h = h + h_mamba
#         # print(f"After Mamba, h shape: {h.shape}, mean: {h.mean()}, std: {h.std()}")
#         for i in range(2, len(self.fc)):#将h放入模型【i】中计算，将获得的结果赋值给h
#             h = self.fc[i](h)
#
#
#
#         return h
#
#
