import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import torch.nn.functional as F
import torchvision.models as models
import torch.optim as optim
from torch.utils.data import Dataset
from ssim_1d import SSIM
from ssim_1d import Made_weights
from scipy import signal
os.environ['CUDA_LAUNCH_BLOCKING'] = '0' #仅在GPU上运行
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:40"
cuda = True if torch.cuda.is_available() else False

def resamplelength(data):
    a = len(data)#统一数据长度为1024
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
        
        #input_sample1 = torch.tensor(resamplelength(input_sample1),dtype=torch.float32)
        #input_sample2 = torch.tensor(resamplelength(input_sample2),dtype=torch.float32)
        input_sample1 = input_sample1.view(1, 1024)
        input_sample2 = input_sample2.view(1, 1024)
        #print(input_sample1.shape)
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
#model.load_state_dict(torch.load('models_fusion2.pth'))
# 创建数据集
input_file1 = '../data1600_800_25sigma.csv'  # 改数据地址
input_file2 = '../data600_800_25sigma_noisefree.csv'

dataset = MyDataset(input_file1,input_file2)
#ssIm = SSIM(64, 1, size_average=False)
made_lable = Made_weights()
# 进行预测
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 定义损失函数和优化器
criterion = nn.MSELoss(reduction='none')
if cuda:
    model.cuda()
    criterion.cuda()
    made_lable.cuda()
#网络参数设置
optimizer = optim.Adam(model.parameters(), lr=0.0001)
mini_batch = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

num_epochs = 1200 
for epoch in range(num_epochs):
    running_loss = 0.0
    for inputs1, inputs2 in mini_batch:
        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)
        #print(inputs1.size())
        outputs = model(inputs1,inputs2)
        #print(inputs1.size())
        weights = made_lable(inputs1,inputs2).to(device)#写在另一个文件里了

        #print(inputs.shape)
        #print(outputs.shape)
        #print(targets.shape)
        # 计算损失
        loss = (criterion(outputs, inputs1)*weights+criterion(outputs, inputs2)*(1.2-weights)).mean(axis=2).sum().to(device)#根据计算的权重计算损失函数，但是在后半部分作了修改权值总和大于1，否则融合的低频数据比较差

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    # 打印损失
    if (epoch + 1) % 1 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss/800:.8f}')

# 保存模型
torch.save(model.state_dict(), 'models_fusion2.pth')
print("模型已保存")

