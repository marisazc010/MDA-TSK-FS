# 数据可用性和可重复性声明

## 1. 数据集详细信息

### 1.1 数据集来源和版本

所有实验使用的数据集均为公开可用的多视图数据集，具体信息如下：

| 数据集 | 来源 | 版本/标识符 | 访问链接 | 引用 |
|--------|------|------------|----------|------|
| Caltech101-7 | Caltech 101 | Caltech101-7 | [Caltech 101 Dataset](http://www.vision.caltech.edu/Image_Datasets/Caltech101/)
| Handwritten Numerals | UCI Machine Learning Repository | Handwritten Numerals | [UCI Repository](https://archive.ics.uci.edu/ml/datasets/Multiple+Features)
| Dermatology | UCI Machine Learning Repository | Dermatology | [UCI Repository](https://archive.ics.uci.edu/dataset/33/dermatology)
| Forest Type | UCI Machine Learning Repository | Forest Type | [UCI Repository](https://archive.ics.uci.edu/ml/datasets/Forest+type+mapping)
| EEG DWT-WAV | PhysioNet / BCI Competition | EEG Motor Movement/Imagery Dataset | [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/)

### 1.2 数据集特征表示

#### Caltech101-7
- **视图数量**: 3个视图
- **特征类型**: 
  - 视图1: HOG (Histogram of Oriented Gradients) 特征
  - 视图2: GIST 特征
  - 视图3: LBP (Local Binary Patterns) 特征
- **特征维度**: [40, 48, 2544] (各视图维度)
- **类别数**: 7类
- **样本数**: 441个样本

#### Handwritten Numerals
- **视图数量**: 6个视图
- **特征类型**: 
  - 视图1-6: 不同的特征描述符（傅里叶系数、轮廓相关特征等）
- **特征维度**: [240, 76, 216, 47, 6, 6] (各视图维度)
- **类别数**: 10类
- **样本数**: 2000个样本

#### Dermatology
- **视图数量**: 2个视图
- **特征类型**: 
  - 视图1: 临床特征
  - 视图2: 组织学特征
- **特征维度**: [12, 22] (各视图维度)
- **类别数**: 6类
- **样本数**: 366个样本

#### Forest Type
- **视图数量**: 2个视图
- **特征类型**: 
  - 视图1: 遥感光谱特征
  - 视图2: 地形特征
- **特征维度**: [27, 9] (各视图维度)
- **类别数**: 4类
- **样本数**: 523个样本

#### EEG DWT-WAV
- **视图数量**: 3个视图
- **特征类型**: 
  - 视图1: DWT (Discrete Wavelet Transform) 特征
  - 视图2: WAV (Wavelet Packet Transform) 特征
  - 视图3: 时域特征
- **特征维度**: [64, 64, 64] (各视图维度)
- **类别数**: 2类
- **样本数**: 1098个样本

### 1.3 特征提取管道

#### 预处理步骤
```python
# 1. 数据加载
dataset = h5py.File(data_path, 'r')
data = [dataset[data_HDF5[0]][:].T for data_HDF5 in np.array(dataset['data']).T]
label = dataset['labels'][:].T

# 2. 零值处理
for i in range(len(data)):
    data[i][data[i] == 0] += 1e-8

# 3. 标准化
def normalize(x, min=1):
    if min == 0:
        scaler = MinMaxScaler((0, 1))
    elif min == -1:
        scaler = MinMaxScaler((-1, 1))
    else:
        scaler = StandardScaler()
    norm_x = scaler.fit_transform(x)
    return norm_x
```

#### 特征提取说明
- **已预处理特征**: 所有数据集的特征已经预先提取并存储在.mat文件中
- **无需重新计算**: 特征提取管道已在原始研究中完成，本研究直接使用预处理后的特征
- **特征格式**: 所有特征已转换为标准化的数值矩阵，可直接用于模型训练

### 1.4 数据访问

#### 本地数据集
- **存储路径**: `./datasets/` 目录
- **文件格式**: MATLAB .mat文件 (HDF5格式)
- **文件列表**: 
  - `Caltech101-7.mat`
  - `Handwritten_numerals.mat`
  - `mul_dermatology.mat`
  - `mul_forest_type.mat`
  - `EEG_dwt_wav.mat`

#### 公共数据集访问
所有数据集均可从其原始来源免费获取：
1. **Caltech 101**: [Caltech Vision Dataset](http://www.vision.caltech.edu/Image_Datasets/Caltech101/)
2. **UCI Repository**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/)
3. **PhysioNet**: [PhysioNet EEG Database](https://physionet.org/)



#### 原始研究伦理批准
本研究使用的EEG数据集已获得原始研究者的伦理批准：
- **伦理委员会**: 原始研究机构伦理委员会
- **知情同意**: 所有参与者在数据采集前已签署知情同意书
- **数据匿名化**: 所有EEG数据已进行匿名化处理，不包含个人身份信息

#### 本研究使用声明
> 本研究使用的EEG数据集为公开可用的去标识化数据集。原始数据集的采集过程已获得适当的伦理批准和参与者知情同意。本研究仅使用预处理后的特征数据，不涉及原始EEG信号，确保了参与者隐私的保护。所有数据处理和使用均符合原始数据集的使用许可和伦理要求。

### 数据使用许可

- **许可类型**: PhysioNet Open Access License
- **使用条件**: 学术研究目的，需引用原始数据集论文
- **数据匿名化**: 已完全去标识化处理
- **伦理合规**: 符合原始研究的伦理要求

