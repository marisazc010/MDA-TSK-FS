import scipy.io as sio
import h5py
import numpy as np

data_path = ['../datasets/Caltech7_3views.mat',
             '../datasets/corel_image.mat',
             '../datasets/EEG_dwt_wav.mat',
             '../datasets/handwritten.mat',
             '../datasets/mul_dermatology.mat',
             '../datasets/mul_forest_type.mat',
             '../datasets/mul_MSRC3.mat',
             '../datasets/mul_SPECTF.mat',
             '../datasets/mul_image_segmentation.mat',
             './datasets/train_test.mat',
             './datasets/train_test_3.mat',
             '../datasets/merge.mat',
             '../datasets/train_hzq.mat',
             './datasets/train_1.mat',
             '../datasets/Handwritten_numerals.mat',
             '../datasets/Caltech101-7.mat',
             '../datasets/train_89.mat',
             '../datasets/MSRCV1.mat',
             ]



class loadDatasets():
    def __init__(self, dataName,noise=False):
        switch = {'Caltech7_3views': 0,  # 注意此处不要加括号
                  'corel_image': 1,
                  'EEG_dwt_wav': 2,
                  'handwritten': 3,
                  'mul_dermatology': 4,
                  'mul_forest_type': 5,
                  'mul_MSRC3': 6,
                  'mul_SPECTF': 7,
                  'mul_image_segmentation': 8,
                  'train_test': 9,
                  'train_test_3': 10,
                  'merge_data':11,
                  'train_hzq':12,
                  'train_1': 13,
                  'Handwritten_numerals': 14,
                  'Caltech101-7': 15,
                  'train_89': 16,
                  'MSRCV1': 17,
                  }

        data_index = switch.get(dataName)
        self.get_data,self.get_label = get_dataset(data_index)
        if noise==True :
            self.get_data=self.get_noise(sigma=1)

    def get_noise(self, sigma):

        half = int(self.get_data[0].shape[0]/2)
        noisy_data=[]
        for i in range(len(self.get_data)):
            data1, data2 = self.get_data[i][:half], self.get_data[i][half:]
            noisy_data1=data1 + np.random.normal(loc=0.0, scale=sigma, size=(half, self.get_data[i].shape[1]))
            noisy_data.append(np.concatenate((noisy_data1, data2)))

            # noisy_data1=self.get_data[i] + np.random.normal(loc=0.0, scale=sigma, size=(self.get_data[i].shape[0], self.get_data[i].shape[1]))
            # noisy_data.append(noisy_data1)
        return noisy_data

def get_dataset(data_index):
    '''
       h5py.File报错:
           情况：当遇到mat文件中包含cell时-使用h5py来读取文件
           步骤：1-将mat文件【升级v7.3】以上--matlab上代码:save('myfile.mat','-v7.3')【本程序数据集，用h5py已经将mat全部升级】
               2-加载数据集dataset：dataset = h5py.File(.data_path, 'r')
               3-数据集dataset中cell文件为A【通过matlab查看详细信息】：array_data = [dataset[i[0]][:].T for i in dataset['A']]
                    补充：--np.array(dataset['data']).T--由于原来数据集1*6cell现在是6*1cell所以需要先转置一下
           注意：第三步中【dataset[i[0]][:].T】必须转置-使得文件保持原有维度，因为读取文件时将数据转置了
           详细解释：https://blog.csdn.net/m0_37678226/article/details/108937660
       '''
    import scipy.io

    # mat_file = "../datasets/train_hzq.mat"
    #
    # try:
    #     data = scipy.io.loadmat(mat_file)
    #     print("MATLAB file keys:", data.keys())  # 打印数据键值
    # except Exception as e:
    #     print("Error loading .mat file:", e)

    dataset = h5py.File(data_path[data_index], 'r')  # 所有数据提取时：需要转置
    # data = np.array(dataset['data']).T

    # data = [dataset[data_HDF5[0]][:].T for data_HDF5 in np.array(dataset['X']).T]
    # label = dataset['Y'][:].T

    data = [dataset[data_HDF5[0]][:].T for data_HDF5 in np.array(dataset['data']).T]  # 【有data文件通过matlab查看】————X为包含cell的文件
    label = dataset['labels'][:].T  # Y为标签文件--此文件Y为double-这是h5py对应写法）
    return data, label


# import os
# import h5py
#
# file_path = "./datasets/merge.mat"
#
# if not os.path.exists(file_path):
#     raise FileNotFoundError(f"文件 {file_path} 不存在，请检查路径！")
#
# with h5py.File(file_path, 'r') as dataset:
#     print("文件成功打开！")