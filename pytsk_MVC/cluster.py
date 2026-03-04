import numpy as np
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import check_array


class BaseFuzzyClustering(object):
    def set_params(self, **params):
        """
        Setting attributes. Implemented to adapt the API of scikit-learn.
        """
        for p, v in params.items():
            setattr(self, p, v)
        return self


def __get_fuzzy_index__(m, N, D):#
    if m == 'auto' and min(N, D - 1) >= 3:
        m_ = min(N, D - 1) / (min(N, D - 1) - 2)
    elif isinstance(m, float) or isinstance(m, int):#判断一个对象的变量类型。
        m_ = float(m)
    else:
        m_ = 2
        print("Warning: auto set does not satisfied min(N, D - 1) >= 3, "
              "min(N, D - 1) = {}, setting m to 2".format(min(N, D - 1)))
    return m_


def __normalize_column__(X):#单个点，占所有总和的比例
    X = np.fmax(X, np.finfo(np.float64).eps)#数组元素的元素最大值。如果要比较的元素之一是 NaN，则 返回非 NAN 元素
    #np.finfo(np.float64).eps：eps是取非负的最小值--用于当计算的IOU为0或为负（但从代码上来看不太可能为负），使用eps来替换
    return X / np.sum(X, axis=0, keepdims=True)#可以理解为'keepdims = True'参数是为了保持结果的维度与原始array相同，否则维度shape会减少一个维度--（3，2）变（2），加了后（3，2）变（1，2）。


def __fcm_update__(data, u_old, m, dist="euclidean"):
    '''
    这个函数实现了损失函数的定义，μ的偏导
    '''
    u_old = __normalize_column__(u_old)#占总和的比例
    u_old = np.fmax(u_old, np.finfo(np.float64).eps)#优化数据，防止为零
    um = u_old ** m#μ的m次方-m为超参数
    # t1=um.sum(axis=1, keepdims=True)
    # t2=np.dot(um, data)
    # cntr=t2/t1
    #这里相当与公式中Cj
    cntr = np.dot(um, data) / um.sum(axis=1, keepdims=True)#20（聚类数）*20（样本特征）占所有样本的聚类总和的比例
    d = cdist(data, cntr, metric=dist).T#样本特征到聚类特征的欧氏距离---即公式中所标注的||x_i-c_j||
    d = np.fmax(d, np.finfo(np.float64).eps)#优化数据防止为零
    # 目标函数Loss————————————————————————————————————
    loss = np.sum(um * d ** 2)#这里就是目标函数
    u = __normalize_column__(d ** (2 / (1 - m)))# 这里对照μ的求导式，其中1-m，在公式中相当与-（m-1），这样写可以使用之前定义的函数__normalize_column__
    return cntr, u, loss, d


def __fcm_predict__(data, cntr, m, dist="euclidean"):
    d = cdist(data, cntr, metric=dist).T#计算两组输入中每对之间的距离，计算使用欧几里得距离(2范数)
    d = np.fmax(d, np.finfo(np.float64).eps)#保证数据非零
    u = __normalize_column__(d ** (2 / (1 - m)))# 这里对照μ的求导式，其中1-m，在公式中相当与-（m-1），这样写可以使用之前定义的函数__normalize_column__
    return u#返回μ


def x2xp(X, U, order):
    """
    Convert matrix :math:`X` and :math:`U` into the consequent input matrix :math:`X_p`
    将x的特征和U的隶属函数转换到后件输入中去
    :param numpy.array x: size: :math:`[N,D]`. Input features.
    :param numpy.array u: size: :math:`[N,R]`. Corresponding membership degree matrix.
    :param int order: 0 or 1. The order of TSK models.
    :return: If :code:`order=0`, return :math:`U` directly, elif :code:`order=1`,
        return the matrix :math:`X_p` with the size of :math:`[N, (D+1)\times R]`.
        Details can be found at [2].
    [2] Wang S, Chung K F L, Zhaohong D, et al. Robust fuzzy clustering neural network
        based on ɛ-insensitive loss function[J]. Applied Soft Computing, 2007, 7(2): 577-584.
    """
    assert order == 0 or order == 1, "Order can only be 0 or 1."
    R = U.shape[1]
    if order == 1:
        N = X.shape[0]
        mem = np.expand_dims(U, axis=1)#拓展（N，R）-》（N，1，R）
        #初始x：为（N,D）=（800，20）
        #np.expand_dims:沿现有的某个轴对一系列数组进行拼接。----x变为（800，21），加了一列数据1
        #np.expand_dims：拓展维度，（800，21）-》（800，21，1）
        X = np.expand_dims(np.concatenate((X, np.ones([N, 1])), axis=1), axis=2)

        #np.repeat：（）：重复几次在哪个维度上重复
        #在维度 axis=2上重复R次：X由（800，21，1）——》（800，21，R）
        X = np.repeat(X, repeats=R, axis=2)
        #mem:为U拓展唯独（N，1，R）
        xp = X * mem
        #xp.reshape，改变数据的维度
        #-1：代表统配符号，即在满足N行的条件下，系统决定列数----（800，21，20）——》（800，420）
        xp = xp.reshape([N, -1])
        return xp
    else:
        return U


def compute_variance(X, U, V):
    """
    Compute the variance of the Gaussian membership function in TSK fuzzy systems.
    After performing the FCM, one can use and to construct the Gaussian membership function based antecedent of a TSK fuzzy system.
    Convert the feature matrix :math:`X` and the membership degree matrix :math:`U`
    into the consequent input matrix :math:`X_p`

    Each row in :math:`X\in\mathbb{R}^{N,D}` represents a :math:`D`-dimension input
    vector. Suppose vector :math:`\mathbf{x}` is one row, and then the consequent input
    matrix :math:`P` is computed as [5] for a first-order TSK:

    .. math::
        &\mathbf{x}_e = (1, \mathbf{x}),\\
        &\tilde{\mathbf{x}}_r = u_r \mathbf{x}_e,\\
        &\mathbf{p} = (\tilde{\mathbf{x}}_1, \tilde{\mathbf{x}}_2, ...,\tilde{\mathbf{x}}_R),

    where :math:`\mathbf{p}` is the corresponding row in :math:`P`, which is a
    :math:`(D+1)\times R`-dimension vector. Then the consequent parameters of TSK can
    be optimized by any linear regression algorithms.


    :param numpy.array x: size: :math:`[N,D]`. Input features.
    :param numpy.array u: size: :math:`[N,R]`. Corresponding membership degree matrix.
    :param int order: 0 or 1. The order of TSK models.
    :return: If :code:`order=0`, return :math:`U` directly, else if :code:`order=1`,
        return the matrix :math:`X_p` with the size of :math:`[N, (D+1)\times R]`.
        Details can be found at [2].

    [2] `Wang S, Chung K F L, Zhaohong D, et al. Robust fuzzy clustering neural network based
        on ɛ-insensitive loss function[J]. Applied Soft Computing, 2007, 7(2): 577-584.
        <https://www.sciencedirect.com/science/article/pii/S1568494606000469>`_
    """
    R = U.shape[0]#获取聚类数
    D = X.shape[1]#获取特征数
    variance = np.zeros([R, D])#零矩阵
    for i in range(D):
        # variance[:, i] = np.sum(
        #     U * ((X[:, i][:, np.newaxis] - V[:, i].T) ** 2).T, axis=1
        # ) / np.sum(U, axis=1)#np.sum(U, axis=1)：隶属函数中对样本求和
        '''测试代码------------------------------------------------------------'''
        # m=X[:, i][:, np.newaxis]
        # m1=V[:, i]
        # md=m-m1#等同于(X[:, i][:, np.newaxis] - V[:, i]):维度（800，1）与维度（20，）相减，形成维度（800，20），相当于同一特征下，样本与聚类中心差值
        # m4=(md**2).T
        # mq=U*((md**2).T)#是对应数据相乘得（20，800），不是矩阵乘法，这里的A*B相当于维度（20，800）乘维度（20，800），
        '''------------------------------------------------------------------------'''
        t1=np.sum(#[:, np.newaxis]:增加新的维度,否则结果为（800），现在为（800，1）
            # X[:, i][:, np.newaxis]：每次取每个特征下的样本，保持为（800，1）维度
            # V[:, i].T：每次提取新的一列数据，维度为（20，）--数据为一维----相当与每个特征下的聚类值
            #相当于：相同特征下，样本到所有聚类中心的差平方（800样本，20聚类中心）乘（！数值乘，非矩阵乘法）μ隶属度，然后（20，800）所有（800样本）求和，得（20，0
            #t1与t2区别：t1是加权的t2（加权内容就是样本到所有聚类中心的差平方（800样本，20聚类中心））
            U * ((X[:, i][:, np.newaxis] - V[:, i]) ** 2).T, axis=1#维度（20，800）消除第二维度，得维度（20，）

        )
        t2=np.sum(U, axis=1)#np.sum(U, axis=1)：隶属函数中对所有样本求和，（20，800）-》（20，）
        variance[:, i] =t1/t2#Compute the variance of the Gaussian membership function in TSK fuzzy systems.shape为（20，i）（聚类中心，特征）
    return variance#shahpe：（c,d）c为聚类中心，d为特征维度-》（20，20）


class FuzzyCMeans(BaseFuzzyClustering, BaseEstimator,  TransformerMixin):
    """
    The fuzzy c-means (FCM) clustering algorithm [1]. This implementation is adopted
    from the `scikit-fuzzy <https://pythonhosted.org/scikit-fuzzy/overview.html>`_ package.
    When constructing a TSK fuzzy system, a fuzzy clustering algorithm is usually used to
    compute the antecedent parameters, after that, the consequent parameters can be computed
    by least-squared error algorithms（最小二乘误差算法）, such as Ridge regression [2]. How to use this class
     can be found at `Quick start <quick_start.html#training-with-fuzzy-clustering>`_.

    The objective function of the FCM is:

    .. math::
        &J = \sum_{i=1}^{N}\sum_{j=1}^{C} U_{i,j}^m\|\mathbf{x}_i - \mathbf{v}_j\|_2^2\\
        &s.t. \sum_{j=1}^{C}\mu_{i,j} = 1, i = 1,...,N,

    :param int n_cluster: Number of clusters, equal to the number of rules :math:`R` of a TSK model.
    :param float/str fuzzy_index: Fuzzy index of the FCM algorithm, default `auto`. If
        :code:`fuzzy_index=auto`, then the fuzzy index is computed as :math:`\min(N, D-1) / (\min(N, D-1)-2)`
        (If :math:`\min(N, D-1)<3`, fuzzy index will be set to 2), according to [3]. Otherwise the given float value is used.
    :param float/str sigma_scale: The scale parameter :math:`h` to adjust the actual standard deviation
        :math:`\sigma` of the Gaussian membership function in TSK antecedent part. If :code:`sigma_scale=auto`,
        :code:`sigma_scale` will be set as :math:`\sqrt{D}`, where :math:`D` is the input dimension [4].
        Otherwise the given float value is used.
    :param str/np.array init: The initialization strategy of the membership grid matrix :math:`U`.
        Support "random" or numpy array with the size of :math:`[R, N]`, where :math:`R` is the number of
        clusters/rules, :math:`N` is the number of training samples. If :code:`init="random"`, the initial
        membership grid matrix will be randomly initialized, otherwise the given matrix will be used.
    :param int tol_iter: The total iteration of the FCM algorithm.
    :param float error: The maximum error that will stop the iteration before maximum iteration is reached.
    :param str dist: The distance type for the :func:`scipy.spatial.distance.cdist` function, default
        "euclidean". The distance function can also be "braycurtis", "canberra", "chebyshev", "cityblock",
        "correlation", "cosine", "dice", "euclidean", "hamming", "jaccard", "jensenshannon", "kulsinski",
        "kulczynski1", "mahalanobis", "matching", "minkowski", "rogerstanimoto", "russellrao", "seuclidean",
        "sokalmichener", "sokalsneath", "sqeuclidean", "yule".
    :param int verbose: If > 0, it will show the loss of the FCM objective function during iterations.
    :param int order: 0 or 1. Decide whether to construct a zero-order TSK or a first-order TSK.
    """

    def __init__(self, n_cluster, fuzzy_index="auto", sigma_scale="auto",
                 init="random", tol_iter=100, error=1e-6, dist="euclidean",
                 verbose=0, order=1):
        self.n_cluster = n_cluster
        self.fuzzy_index = fuzzy_index
        self.sigma_scale = sigma_scale
        self.init = init
        self.tol_iter = tol_iter
        assert self.tol_iter > 1, "tol_iter must > 1."
        self.error = error
        self.dist = dist
        self.verbose = verbose
        self.order = order

    def get_params(self, deep=True):#search.fit进来后先调用：get_params-》 __init__——》et_params-》 __init__。。。。。。不停循环，
        # 系统就开始跑结果，然后【CV 1/5; 400/400] 停下
        # 然后跳转到BaseFuzzyClustering---》回到get_params函数-》 __init__循环几次
        #跳转到fit(self, X, y=None)函数，
        return {
            "n_cluster": self.n_cluster,
            "fuzzy_index": self.fuzzy_index,
            "sigma_scale": self.sigma_scale,
            "init": self.init,
            "tol_iter": self.tol_iter,
            "error": self.error,
            "dist": self.dist,
            "verbose": self.verbose,
            "order": self.order,
        }

    def fit(self, X, y=None):
        """
        Run the FCM algorithm.

        :param numpy.array X: Input array with the size of :math:`[N, D]`, where :math:`N` is the number
            of training samples, and :math:`D` is number of features.
        :param numpy.array y: Not used. Pass None.
        """
        check_array(X, ensure_2d=True)#对数组、列表、稀疏矩阵或类似内容的输入验证。
        N, D = X.shape[0], X.shape[1]

        self.m_ = __get_fuzzy_index__(self.fuzzy_index, N, D)
        self.scale_ = np.sqrt(D) if self.sigma_scale == "auto" else self.sigma_scale#开平方---x=A if 1条件 else B：如果满足一条件执行x=A，否则执行x=B
        self.n_features = D#更新特征数

        if self.init == "random":
            u = np.random.rand(self.n_cluster, N)#生成一个随机数组，形状为self.n_cluster*N（规则数（聚类数）*样本数）
            u = __normalize_column__(u)#求每个数据在所有聚类数据和中的比例------相当于使得u满足FCM的μ总和为1的条件
        elif isinstance(self.init, np.ndarray):#如果init是np.ndarray类型，那么则执行相应的语句
            u = __normalize_column__(self.init)
        else:
            raise ValueError("Unsupported init param, must be \"random\" or "
                             "numpy.ndarray of size [n_clusters, n_samples]")
        self.iter_cnt = 0
        cntr = None
        self.loss_hist = []
        for t in range(self.tol_iter):
            uold = u.copy()
            cntr, u, loss, d = __fcm_update__(X, uold, self.m_, self.dist)#定义了损失函数，μ偏导,c偏导等
            change = np.linalg.norm(uold - u, ord=2)#求范数--ord=2（2范数）
            self.loss_hist.append(loss)#把损失函数放到loss_hist中
            if self.verbose > 0:
                print('[FCM Iter {}] Loss: {:.4f}, change: {:.4f}'.format(t, loss, change))
            if change < self.error:#直到小于这个误差值时，结束迭代
                break
            self.iter_cnt += 1#记录迭代次数
        self.fitted = True
        self.cluster_centers_ = cntr#将刚刚得到的Cj赋值到聚类中心
        self.membership_degrees_ = u#成员函数即为隶属度函数
        self.variance_ = compute_variance(X, self.membership_degrees_, self.cluster_centers_) * self.scale_

    def predict(self, X, y=None):
        """
        Predict the membership degrees of :code:`X` on each cluster.

        :param numpy.array X: Input array with the size of :math:`[N, D]`, where :math:`N` is the number
            of training samples, and :math:`D` is number of features.
        :param numpy.array y: Not used. Pass None.
        :return: return the membership degree matrix :math:`U` with the size of :math:`[N, R]`, where :math:`N`
            is the number of samples of :code:`X`, and :math:`R` is the number of clusters/rules. :math:`U_{i,j}`
            represents the membership degree of the :math:`i`-th sample on the :math:`r`-th cluster.
        """
        u = __fcm_predict__(X, self.cluster_centers_, self.m_, self.dist)#重新计算一下μ
        return u.T

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)#先进行拟合，也就是fcm的核心算法
        return self.transform(X, y)

    def transform(self, X, y=None):
        """
        Compute the membership degree matrix :math:`U`, and use :math:`X` and :math:`U` to get the consequent
        input matrix :math:`P` using function :func:`x2xp(x, u, order) <x2xp>`

        :param numpy.array X: Input array with the size of :math:`[N, D]`, where :math:`N` is the number of
            training samples, and :math:`D` is number of features.
        :param numpy.array y: Not used. Pass None.
        :return: return the consequent input :math:`P` with the size of :math:`[N, (D+1)\times R]`, where
            :math:`N` is the number of test samples, :math:`D` is number of features, :math:`R` is the number
            of clusters/rules.
        """
        #np.expand_dims：拓展维度，axis=A，就是在第A维度熵拓展为1
        #sample：shape是( 360， 480)，而模型的输入要求是( 1, 360 , 480 ) 或者是 ( 360 , 480 ,1 )，那么可以通过np.expand_dims（a,axis=0）或者np.expand_dims（a,axis=-1）
        #(np.expand_dims(X, axis=2)：维度就从（800，20）-》（800，20，1）
        #np.expand_dims(self.cluster_centers_.T, axis=0)：从（20，20）-》（1，20，20）保证了维度对应，且中间的转置，保正了含义对应（样本，特征，聚类中心）
        #(2 * self.variance_.T + 1e-12)：Compute the variance of the Gaussian membership function in TSK fuzzy systems.shape（20，20），转置后（特征，聚类中心）
        #d=(800,20,20)/(20,20)=(800,20,20)//相当于800个（20，20）分别除（20，20）
        d = -(np.expand_dims(X, axis=2) - np.expand_dims(self.cluster_centers_.T, axis=0)) ** 2 \
            / (2 * self.variance_.T + 1e-12)#d:（800，20，20）（样本，特征，聚类中心）
        #np. exp(x)   e的x幂次方
        d = np.exp(np.sum(d, axis=1)) # np.sum(d, axis=1)：特征求和（800，20，20）-》（800，20）（样本，聚类中心）
        d = np.fmax(d, 1e-16)#防止为零
        #np.sum(d, axis=1, keepdims=True) ：（800，20）-》（800，1）对聚类中心求和，且 keepdims=True保持维度不变
        #u=（800，20）/（800，1），每个聚类中心占聚类中心总和比例
        u = d / np.sum(d, axis=1, keepdims=True)
        return x2xp(X, u, self.order)
