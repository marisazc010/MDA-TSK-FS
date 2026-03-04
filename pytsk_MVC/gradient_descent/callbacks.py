from sklearn.metrics import accuracy_score
import os

class Callback:
    """
    Similar as the callback class in Keras, our package provides a simplified version
    of callback, which allow users to monitor metrics during the training.
    We strongly recommend uses to custom their callbacks, here we provide two
    examples, :func:`EvaluateAcc <EvaluateAcc>` and :func:`EarlyStoppingACC <EarlyStoppingACC>`.
    """
    def on_batch_begin(self, wrapper):
        pass

    def on_batch_end(self, wrapper):
        pass

    def on_epoch_begin(self, wrapper):
        pass

    def on_epoch_end(self, wrapper):
        pass


class EvaluateAcc(Callback):
    """

    Evaluate the accuracy during training.

    :param numpy.array X: Feature matrix with the size of :math:`[N, D]`.
    :param numpy.array y: Label matrix with the size of :math:`[N, 1]`.
    """
    def __init__(self, X, y, verbose=0):
        super(EvaluateAcc, self).__init__()
        self.X, self.y = X, y
        self.verbose = verbose
        self.logs = []

    def on_epoch_end(self, wrapper):
        cur_log = {}
        y_pred = wrapper.predict(self.X).argmax(axis=1)
        acc = accuracy_score(y_true=self.y, y_pred=y_pred)
        cur_log["epoch"] = wrapper.cur_epoch
        cur_log["acc"] = acc
        self.logs.append(cur_log)
        if self.verbose > 0:
            print("[Epoch {:5d}] Test ACC: {:.4f}".format(cur_log["epoch"], cur_log["acc"]))


class EarlyStoppingACC(Callback):
    """

    Early-stopping by classification accuracy.通过分类准确性提前停止。

    :param numpy.array X: Feature matrix with the size of :math:`[N, D]`.
    :param numpy.array y: Label matrix with the size of :math:`[N, 1]`.
    :param int patience: Number of epochs with no improvement after which training will be stopped.
    :param int verbose: verbosity mode.
    :param str save_path: If :code:`save_path=None`, do not save models, else save the model
        with the best accuracy to the given path.
    """
    def get_new_log_filename(self):
        """ 自动递增 output_n.txt 文件名 """
        files = [f for f in os.listdir("output_89") if f.startswith("output_") and f.endswith(".txt")]
        nums = [int(f.split("_")[1].split(".")[0]) for f in files if f.split("_")[1].split(".")[0].isdigit()]
        new_num = max(nums) + 1 if nums else 1
        return f"output_89/output_{new_num}.txt"

    def __init__(self, X, y, patience=1, verbose=0, save_path=None):
        super(EarlyStoppingACC, self).__init__()
        self.X, self.y = X, y
        self.verbose = verbose
        self.patience = patience
        self.best_acc = 0
        self.cnt = 0
        self.logs = []
        self.save_path = save_path

        os.makedirs("output_89", exist_ok=True)
        self.log_file = self.get_new_log_filename()



    def on_epoch_end(self, wrapper):#计算验证准确性并确定是否停止训练
        cur_log = {}
        y_preds = []
        #-----------------------model预测-----------------------------
        y_preds,test_loss = wrapper.predict(self.X,self.y,wrapper.cur_epoch)

        acc = accuracy_score(y_true=self.y, y_pred=y_preds)

        if acc > self.best_acc:
            self.best_acc = acc#更新最好成绩
            self.cnt = 0
            if self.save_path is not None:
                wrapper.save(self.save_path)#保存路径
        else:#不更新
            self.cnt += 1
            if self.cnt > self.patience:#当无法更新最好正确率，达到一定次数，停止训练
                wrapper.stop_training = True#
        #------------储存相关准确度数据-------------------------
        cur_log["epoch"] = wrapper.cur_epoch
        cur_log["acc"] = acc
        cur_log["best_acc"] = self.best_acc
        self.logs.append(cur_log)

        log_text = "[Epoch {:5d}] EarlyStopping Callback ACC: {:.4f}, Best ACC: {:.4f}\n".format(
            cur_log["epoch"], cur_log["acc"], cur_log["best_acc"]
        )

        # **写入文件**
        with open(self.log_file, "a") as f:
            f.write(log_text)

        if self.verbose > 0:
            print("[Epoch {:5d}] EarlyStopping Callback ACC: {:.4f}, Best ACC: {:.4f}".format(cur_log["epoch"], cur_log["acc"], cur_log["best_acc"]))

