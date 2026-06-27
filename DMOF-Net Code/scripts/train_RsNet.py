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


# 均方误差MSE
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


    log_path = 'RsNet_hyper-trim_print_out.txt'
    log_file = open(log_path, 'a')
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
        def flush(self):
            for f in self.files:
                f.flush()
    sys.stdout = Tee(sys.__stdout__, log_file)

    start_time = datetime.datetime.now()
    print("Started at: " + str(start_time))


    os.makedirs('weights', exist_ok=True)

    fold = 1

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_index, test_index in kf.split(x1, y):
        print("第{}折交叉验证".format(fold))

        train_x1, train_y = x1.values[train_index], y.values[train_index]
        train_x2, train_y = x2.values[train_index], y.values[train_index]
        train_x3, train_y = x3.values[train_index], y.values[train_index]

        test_x1, test_y = x1.values[test_index], y.values[test_index]
        test_x2, test_y = x2.values[test_index], y.values[test_index]
        test_x3, test_y = x3.values[test_index], y.values[test_index]

        train_dataset = MyDataset(root1=pd.DataFrame(train_x1), root2=pd.DataFrame(train_x2),
                                  root3=pd.DataFrame(train_x3), root4=pd.DataFrame(train_y),
                                  transform=data_transform["train"], step='train')

        train_num = len(train_dataset)

        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=2, shuffle=True,
                                                   num_workers=0)

        validate_dataset = MyDataset(root1=pd.DataFrame(test_x1), root2=pd.DataFrame(test_x2),
                                     root3=pd.DataFrame(test_x3), root4=pd.DataFrame(test_y),
                                     transform=data_transform["val"], step='val')

        validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                      batch_size=2, shuffle=True,
                                                      num_workers=0)

        net = Centralnet_rsnet()
        net.to(device)

        loss_function = nn.MSELoss()
        optimizer = optim.Adam(net.parameters(), lr=0.001, eps=1e-8)


        epochs = 50
        best_train_mse = 10000000
        best_val_mse = 10000000
        best_train_mae = 10000000
        best_val_mae = 10000000
        best_train_r2 = -10
        best_val_r2 = -10
        best_epoch = 0


        save_path1 = 'weights/multi_RSNet{}kf_MAE.pth'.format(fold)
        save_path2 = 'weights/multi_RSNet{}kf_MSE.pth'.format(fold)
        save_path3 = 'weights/multi_RSNet{}kf_R2.pth'.format(fold)

        train_steps = len(train_loader)
        for epoch in range(epochs):
            # train
            net.train()
            train_running_loss = 0.0
            train_running_MAE = 0.0
            train_running_R2 = 0.0
            train_bar = tqdm(train_loader)
            for step, data in enumerate(train_bar):
                m1, m2, m3, label_train = data
                m1 = m1.unsqueeze(1)
                m2 = m2.unsqueeze(1)
                m3 = m3.unsqueeze(1)

                m1 = m1.to(device)
                m2 = m2.to(device)
                m3 = m3.to(device)
                m1 = m1.float()
                m2 = m2.float()
                m3 = m3.float()

                label_train = label_train.to(device)
                label_train = label_train.float()

                optimizer.zero_grad()
                output_mid = net(m1, m2, m3)

                loss = loss_function(output_mid, label_train)

                grad_w1 = torch.autograd.grad(loss, net.ww, retain_graph=True)[0]
                net.ww.data -= 0.00007 * grad_w1

                loss.backward()
                optimizer.step()

                np_outputs = output_mid.detach().cpu().numpy()
                np_label = label_train.detach().cpu().numpy()
                df_outputs = pd.DataFrame(np_outputs)
                df_label = pd.DataFrame(np_label)

                train_bar.desc = "train{} epoch[{}/{}] loss:{:.5f}".format(fold, epoch,
                                                                           epochs,
                                                                           loss)

                train_running_loss += loss.item()
                train_running_MAE += np.mean(MAE(df_outputs, df_label))
                train_running_R2 += np.mean(R2(df_outputs, df_label))


            n_train_batches = len(train_loader)
            if best_train_mse > train_running_loss / n_train_batches:
                best_train_mse = train_running_loss / n_train_batches
                print("epoch: {}, best_train_{}_mse: {}".format(epoch, fold, best_train_mse))
            if best_train_mae > train_running_MAE / n_train_batches:
                best_train_mae = train_running_MAE / n_train_batches
                print("epoch: {}, best_train_{}_mae: {}".format(epoch, fold, best_train_mae))
            if best_train_r2 < train_running_R2 / n_train_batches:
                best_train_r2 = train_running_R2 / n_train_batches
                print("epoch: {}, best_train_{}_r2: {}".format(epoch, fold, best_train_r2))

            # val
            net.eval()
            val_running_loss = 0.0
            val_running_MAE = 0.0
            val_running_R2 = 0.0
            val_bar = tqdm(validate_loader)
            for step, data in enumerate(val_bar):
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

                label_val = label_val.to(device)
                label_val = label_val.float()

                optimizer.zero_grad()
                output_mid = net(n1, n2, n3)

                loss = loss_function(output_mid, label_val)

                np_outputs = output_mid.detach().cpu().numpy()
                np_label = label_val.detach().cpu().numpy()
                df_outputs = pd.DataFrame(np_outputs)
                df_label = pd.DataFrame(np_label)
                val_bar.desc = "val{} epoch[{}/{}] loss:{:.5f}".format(fold, epoch, epochs, loss)

                val_running_loss += loss.item()
                val_running_MAE += np.mean(MAE(df_label, df_outputs))
                val_running_R2 += np.mean(R2(df_label, df_outputs))


            n_val_batches = len(validate_loader)
            if best_val_mse > val_running_loss / n_val_batches:
                best_val_mse = val_running_loss / n_val_batches
                print("epoch: {}, best_val_{}_mse: {}".format(epoch, fold, best_val_mse))
                best_epoch = epoch
                torch.save(net.state_dict(), save_path2)

            if best_val_mae > val_running_MAE / n_val_batches:
                best_val_mae = val_running_MAE / n_val_batches
                print("epoch: {}, best_val_{}_mae: {}".format(epoch, fold, best_val_mae))
                best_epoch = epoch
                torch.save(net.state_dict(), save_path1)

            if best_val_r2 < val_running_R2 / n_val_batches:
                best_val_r2 = val_running_R2 / n_val_batches
                print("epoch: {}, best_val_{}_r2: {}".format(epoch, fold, best_val_r2))
                best_epoch = epoch
                torch.save(net.state_dict(), save_path3)

            # [MOD] early stopping patience 从 100 改为 20
            if epoch - best_epoch > 20:
                fold += 1
                break
        else:

            fold += 1

    end_time = datetime.datetime.now()
    print("Ended at: " + str(end_time))
    print('Finished Training')
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == '__main__':
    main()
