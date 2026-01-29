import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset
from ssim_1d import SSIM
from scipy import signal
os.environ['CUDA_LAUNCH_BLOCKING'] = '0' #仅在GPU上运行
cuda = True if torch.cuda.is_available() else False


def resamplelength(data):
    a = len(data)
    new = 1024
    fram1 = np.zeros([1,new])
    fram1 = signal.resample_poly(data,new,a)
    fram1 = fram1.reshape(1,new)       
    return fram1
    
# 自定义数据集类
class MyDataset(Dataset):
    def __init__(self, input_file1, input_file2):
        self.input_data1 = pd.read_csv(input_file1, header=None)
        self.input_data2 = pd.read_csv(input_file2, header=None)

    def __len__(self):
        return len(self.input_data1)

    def __getitem__(self, index):
        input_sample1 = torch.tensor(self.input_data1.iloc[index, :].values, dtype=torch.float32)
        input_sample2 = torch.tensor(self.input_data2.iloc[index, :].values, dtype=torch.float32)
        # print(self.input_data.shape)
        #input_sample1 = input_sample1.view(1, 1024)
        #input_sample2 = input_sample2.view(1, 1024)
        input_sample1 = torch.tensor(resamplelength(input_sample1),dtype=torch.float32)
        input_sample2 = torch.tensor(resamplelength(input_sample2),dtype=torch.float32)
        input_sample1 = input_sample1.view(1, 1024)
        input_sample2 = input_sample2.view(1, 1024)
        return input_sample1,input_sample2

class my_model(nn.Module):
    def __init__(self):
        super(my_model, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=64, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),  # input=batch_size*尺度*seq_num
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2, stride=2),
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(in_channels=256, out_channels=256, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Upsample(size=512, mode='linear', align_corners=True),
            nn.Conv1d(in_channels=256, out_channels=128, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Upsample(size=1024, mode='linear', align_corners=True),
            nn.Conv1d(in_channels=128, out_channels=64, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=1, kernel_size=5, padding='same', stride=1),
            nn.BatchNorm1d(1)
    )

    def fusion(self,out1,out2):
        out = torch.max(out1,out2)
        return out

    def forward(self, x1,x2):  # 输入的x大概是1*seq_num
        out1 = self.encoder(x1)
        out2 = self.encoder(x2)
        out = self.fusion(out1,out2)
        # out = self.dropout(out)
        out = self.decoder(out)
        return out

model = my_model()
model.load_state_dict(torch.load('models_fusion2.pth'))
# 创建数据集

input_file1 = 'road1_1600.csv'
input_file2 = 'road1_900.csv'
#input_file1 = '../data1600_800_25sigma.csv'  # 改地址
#input_file2 = '../data600_800_25sigma_noisefree.csv'
dataset = MyDataset(input_file1,input_file2)
ssIm = SSIM(64, 1, size_average=False)
#made_lable = MSESSIM()
# 进行预测
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
k = 0
if cuda:
    model.cuda()
    #made_lable.cuda()
    ssIm.cuda()

#mini_batch = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
x_values = list(np.arange(0,25,25/1024))
kk = 1024
out = []
with torch.no_grad():
    for inputs1, inputs2 in dataset:
        inputs1 = inputs1.view(1,1,-1)
        inputs2 = inputs2.view(1,1,-1)
        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)
        k = k + 1
        if (k >= 1): 
            output = model(inputs1, inputs2)
            #ref = ssIm(inputs1, inputs2)
        #print(inputs1.size())
            #lable = made_lable(inputs1,inputs2,ref)
            #lable = lable.to(device)
            output = output.squeeze()
            inputs1 = inputs1.squeeze()
            inputs2 = inputs2.squeeze()
            #lable = lable.squeeze() 
            #fig, ax = plt.subplots(3, 1)
            #ax1 = ax[0]
            #ax1.plot(x_values, inputs1.cpu().numpy(), label='1500MHZ')
            #ax1.set_ylim(-1, 1)
            #ax1.set_xlabel("Time/ns", fontsize=16)  # 添加x轴坐标标签，后面看来没必要会删除它，这里只是为了演示一下。
            #ax1.set_ylabel("E(V/m)", fontsize=10)  # 添加y轴标签，设置字体大小为16，这里也可以设字体样式与颜色
            #ax1.grid(True)
            #ax1.legend()
            #ax2 = ax[1]
            #ax2.plot(x_values, inputs2.cpu().numpy(), label='900MHZ')
            #ax2.set_ylim(-1, 1)
            #ax2.set_xlabel("Time/ns", fontsize=16)
            #ax2.set_ylabel("E(V/m)", fontsize=10)
            #ax2.grid(True)
            #ax2.legend()
            #ax3 = ax[2]
            #ax3.plot(output.cpu().numpy(), label='Result')
            ##ax3.set_ylim(-1, 1)
            #ax3.set_xlabel("Time(ns)", fontsize=16)
            #ax3.set_ylabel("E(V/m)", fontsize=10)
            #ax3.grid(True)
            #ax3.legend()
            #plt.show()
        out.append(output.tolist())

mid = pd.DataFrame(out)
mid.to_csv('test1_net_road_1.csv',header=False,index=False)


