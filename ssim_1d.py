import torch
import torch.nn.functional as F
from math import exp
# 创建一维高斯分布向量
def gaussian(window_size, sigma):
    #print(window_size)
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2) / float(2 * sigma ** 2) for x in range(window_size)])
    return gauss / gauss.sum()

# 创建高斯核
def create_window(window_size, channel=1):
    # unqueeze(1) 在第二维上增加一个维度
    #print('15',window_size)
    _1D_window = gaussian(window_size, 1.5)
    # t() 转置
    _2D_window = _1D_window.float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size).contiguous()
    return window

# 计算ssim
# 采用归一化的高斯核来 代替计算像素的均值
def ssim(img1, img2, window, window_size, channel=1, step=32, size_average=True):
    mu1 = F.conv1d(img1, window, padding=window_size // 2, stride=step, groups=channel)
    mu2 = F.conv1d(img2, window, padding=window_size // 2, stride=step, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv1d(img1 * img1, window, padding=window_size // 2, stride=step, groups=channel) - mu1_sq
    sigma2_sq = F.conv1d(img2 * img2, window, padding=window_size // 2, stride=step, groups=channel) - mu2_sq
    sigma_12 = F.conv1d(img1 * img2, window, padding=window_size // 2, stride=step, groups=channel) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma_12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map

class SSIM(torch.nn.Module):
    def __init__(self, window_size=16, channel=1, step=32, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel
        self.step = step
        #print('51',window_size)
        self.window = create_window(window_size, channel)

    def forward(self, img1, img2):
        #print(img1.size())
        (_, channel, _) = img1.size()
        window = self.window
        if img1.is_cuda:
            window.cuda(img1.get_device())
        window = window.type_as(img1)
        self.window = window
        self.channel = channel
        return ssim(img1, img2, self.window, self.window_size, channel, self.step, self.size_average)
#if __name__ == '__main__':
#    A = torch.randn(1,1,64)
#    B = torch.randn(1,1,64)
#    ssIm = SSIM(16,1,size_average=False)
#    C = ssIm(A,B)
#    print(C)

class Made_weights(torch.nn.Module):
    def __init__(self):
        super(Made_weights, self).__init__()
    def forward(self, x1, x2):
        (m, _, n) = x1.size()
        new = torch.zeros(x1.size())
        sum_power = (x1**2).sum(axis=2).squeeze()#.view(1,1)
        #print(m,n)
        #print(sum_power.shape)
        for i in range(m):
            power = 0
            for j in range(n):
                power += x1[i,0,j]**2/sum_power[i]
                if power <= 0.967:
                    new[i,0,j] = 1.2
                elif power > 0.967 and power <= 0.978:
                    new[i,0,j] = x1[i,0,j]**2/(x1[i,0,j]**2+x2[i,0,j]**2)
                else:
                    new[i,0,j] = 0
            #print(power)
        return new
