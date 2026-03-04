import torch
from torch import nn

import numpy as np

a = np.arange(1,13).reshape(2,6)
b,c = np.split(a,[-1],axis=1)
d,e = np.hsplit(a,[-1])