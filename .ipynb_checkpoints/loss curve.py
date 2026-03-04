

import matplotlib

matplotlib.use('TkAgg')  # 或者 'Qt5Agg'，都行
import json
import matplotlib.pyplot as plt

# ---------- 保存 history ----------
def save_history(history_cb, dataset_name):
    history = {
        "loss": history_cb.losses,
        "acc": history_cb.accs
    }
    with open(f"history_{dataset_name}.json", "w") as f:
        json.dump(history, f)
    print(f"Saved history for {dataset_name} -> history_{dataset_name}.json")


# ---------- 读取多个 history 并绘制 ----------
def load_history(dataset_name):
    with open(f"history_{dataset_name}.json", "r") as f:
        return json.load(f)

def _ema_smooth(vals, beta=0.9):
    smoothed, avg = [], 0.0
    for i, v in enumerate(vals, 1):
        avg = beta * avg + (1 - beta) * v
        smoothed.append(avg / (1 - beta**i))
    return smoothed


def plot_multi_loss(histories, smooth=False, beta=0.9, normalize=False, save_path=None):
    """
    histories: list of dict, 每个 dict 包含 'loss' 列表和 'name'
        e.g., {"loss": [...], "name": "Caltech7"}
    smooth: bool, 是否使用 EMA 平滑曲线
    beta: float, EMA 平滑系数
    normalize: bool, 是否对每个数据集 loss 做归一化（0~1）
    save_path: str, 保存路径，None 则显示图
    """

    def _ema_smooth(vals, beta):
        smoothed, avg = [], 0.0
        for i, v in enumerate(vals, 1):
            avg = beta * avg + (1 - beta) * v
            smoothed.append(avg / (1 - beta ** i))
        return smoothed

    plt.figure(figsize=(8, 5))
    cnt =0
    for h in histories:
        name = h.get("name", "Dataset")
        loss = h.get("loss", [])
        if smooth:
            loss = _ema_smooth(loss, beta)
        if normalize and len(loss) > 0:
            max_l = max(loss)
            if max_l > 0:
                loss = [l / max_l for l in loss]
        plt.plot(range(1, len(loss) + 1), loss, label=dataset_names1[cnt])
        cnt+=1

    plt.xlabel("Epoch")
    plt.ylabel("Loss" + (" (normalized)" if normalize else ""))
    plt.title("Training Loss Convergence")
    plt.legend()
    plt.grid(True, alpha=0.25)

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    else:
        plt.show()


# ---------- 使用示例 ----------
dataset_names = ["Caltech7", "Handwritten", "mul_forest_type","mul_dermatology","EEG_dwt_wav"]
dataset_names1 = ["Caltech7", "Handwritten", "Forest","Dermatology","EEG"]
histories = []
for name in dataset_names:
    h = load_history(name)
    h["name"] = name
    histories.append(h)

plot_multi_loss(histories, smooth=True, beta=0.95)
