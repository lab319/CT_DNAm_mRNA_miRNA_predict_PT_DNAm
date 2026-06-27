import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import Dataset, Subset
import torch.optim as optim
from tqdm import tqdm
from torch.autograd import Variable
import glob
from PIL import Image
import random
import pandas as pd
from models.centralnet_rsnet import Centralnet_rsnet
import datetime
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import save_image
from math import sqrt
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import KFold
import sys


def R2(x, y):
    Out_R = x.corrwith(y, axis=1, method='pearson').apply(np.square)
    return Out_R


def MAE(x, y):
    length = len(list(y.index))
    Out_MAE = []
    for i in range(0, length):
        aa_1 = x.iloc[i, :]
        bb_1 = y.iloc[i, :]
        cc_1 = mean_absolute_error(bb_1, aa_1)
        Out_MAE.append(cc_1)
    return Out_MAE


# MSE
def MSE(x, y):
    length = len(list(y.index))
    Out_MSE = []
    for i in range(0, length):
        aa_1 = x.iloc[i, :]
        bb_1 = y.iloc[i, :]
        cc_1 = mean_squared_error(bb_1, aa_1)
        Out_MSE.append(cc_1)
    return Out_MSE


class MyDataset(Dataset):
    def __init__(self, root1, root2, root3, root4, transform, step):
        self.root1 = root1
        self.root2 = root2
        self.root3 = root3
        self.root4 = root4
        self.transform = transform
        self.step = step

    def __getitem__(self, index):
        x1 = self.root1.iloc[index].to_numpy()
        x2 = self.root2.iloc[index].to_numpy()
        x3 = self.root3.iloc[index].to_numpy()
        label = self.root4.iloc[index].to_numpy()

        data1 = torch.DoubleTensor(x1)
        data2 = torch.DoubleTensor(x2)
        data3 = torch.DoubleTensor(x3)
        label = torch.DoubleTensor(label)

        return data1, data2, data3, label

    def __len__(self):
        return len(self.root1)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    data_transform = {
        "train": transforms.Compose([
            transforms.ToTensor()
        ]),
        "val": transforms.Compose([
            transforms.ToTensor()
        ])}


    mRNA = 'data/Jap_mRNA.txt'
    Methylation = 'data/Jap_Methylation_CT.txt'
    miRNA = 'data/Jap_miRNA.txt'
    target = 'data/Jap_Methylation_PT.txt'

    x1 = pd.read_csv(mRNA, delimiter='\t', index_col=0)
    x2 = pd.read_csv(miRNA, delimiter='\t', index_col=0)
    x3 = pd.read_csv(Methylation, delimiter='\t', index_col=0)
    y = pd.read_csv(target, delimiter='\t', index_col=0)
    out = pd.DataFrame(index=list(y.index), columns=list(y.columns))

    start_time = datetime.datetime.now()
    print("Started at: " + str(start_time))

    fold = 1

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_index, test_index in kf.split(x1, y):
        print("Fold {} cross-validation".format(fold))

        test_x1, test_y = x1.values[test_index], y.values[test_index]
        test_x2, test_y = x2.values[test_index], y.values[test_index]
        test_x3, test_y = x3.values[test_index], y.values[test_index]
        A = pd.DataFrame()
        train_dataset = MyDataset(root1=pd.DataFrame(test_x1), root2=pd.DataFrame(test_x2),
                                     root3=pd.DataFrame(test_x3), root4=pd.DataFrame(test_y),
                                     transform=data_transform["train"], step='train')

        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                      batch_size=2, shuffle=False,
                                                      num_workers=0)

        net = Centralnet_rsnet()

        weights_path = "weights/multi_RSNet{}kf_MAE.pth".format(fold)

        net.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        fold = fold + 1
        net.to(device)

        net.eval()
        epochs = 1
        for epoch in range(epochs):
            train_bar = tqdm(train_loader)
            for step, data in enumerate(train_bar):
                n1, n2, n3, label_val = data
                n1 = n1.unsqueeze(1)
                n2 = n2.unsqueeze(1)
                n3 = n3.unsqueeze(1)

                n1 = n1.to(device)
                n2 = n2.to(device)
                n3 = n3.to(device)
                n1 = n1.float()
                n2 = n2.float()
                n3 = n3.float()

                output_mid = net(n1, n2, n3)

                np_outputs = output_mid.detach().cpu().numpy()
                df_outputs = pd.DataFrame(np_outputs)

                A = pd.concat([A, df_outputs], ignore_index=True)
        out.iloc[test_index, :] = A.values

    out.to_csv('multi_RSnet_Predict_PT_MAE.txt', sep='\t')
    end_time = datetime.datetime.now()
    print("Ended at: " + str(end_time))
    print('Finished Training')


if __name__ == '__main__':
    main()
