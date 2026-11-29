import torch
import torch.nn as nn
from model.convolution_lstm import ConvLSTM


def attention(hs, chi=5.0):
    """論文 Eq.4。

    hs: (T, C, H, W),T 個時間步的 hidden state,最後一步是 group-level context。
    alpha_i = softmax_i( Vec(H_t)^T Vec(H_i) / chi ),輸出 sum_i alpha_i * H_i
    原專案的錯誤:softmax 沒指定 dim(4D 時預設對 channel),又對空間維度做矩陣乘法。
    """
    T = hs.size(0)
    flat = hs.reshape(T, -1)                           # (T, C*H*W)
    alpha = torch.softmax(flat @ flat[-1] / chi, dim=0)  # (T,),對時間步做 softmax
    out = (alpha.unsqueeze(1) * flat).sum(dim=0)       # (C*H*W,)
    return out.reshape(hs.shape[1:]), alpha


def _enc_sizes(n):
    """各 conv 層輸出的邊長(對應 CnnEncoder 的 kernel/stride/padding)。n=30 -> 30,15,8,4"""
    s1 = n
    s2 = (s1 + 2 - 3) // 2 + 1
    s3 = (s2 + 2 - 2) // 2 + 1
    s4 = (s3 - 2) // 2 + 1
    return s1, s2, s3, s4


class CnnEncoder(nn.Module):
    def __init__(self, in_channels_encoder):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels_encoder, 32, 3, 1, 1), nn.SELU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), nn.SELU())
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, 2, 2, 1), nn.SELU())
        self.conv4 = nn.Sequential(nn.Conv2d(128, 256, 2, 2, 0), nn.SELU())

    def forward(self, X):
        c1 = self.conv1(X)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        return c1, c2, c3, c4


class Conv_LSTM(nn.Module):
    def __init__(self, n=30, chi=5.0):
        super().__init__()
        s1, s2, s3, s4 = _enc_sizes(n)
        self.chi = chi
        self.conv1_lstm = ConvLSTM(32, 32, 3, (s1, s1))
        self.conv2_lstm = ConvLSTM(64, 64, 3, (s2, s2))
        self.conv3_lstm = ConvLSTM(128, 128, 3, (s3, s3))
        self.conv4_lstm = ConvLSTM(256, 256, 3, (s4, s4))
        self.last_alpha = None  # 方便檢查 attention 權重是否退化成 one-hot

    def forward(self, c1, c2, c3, c4):
        outs, alphas = [], []
        for lstm, x in ((self.conv1_lstm, c1), (self.conv2_lstm, c2),
                        (self.conv3_lstm, c3), (self.conv4_lstm, c4)):
            h, a = attention(lstm(x), self.chi)
            outs.append(h.unsqueeze(0))
            alphas.append(a.detach())
        self.last_alpha = alphas
        return tuple(outs)


class CnnDecoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.deconv4 = nn.Sequential(nn.ConvTranspose2d(in_channels, 128, 2, 2, 0, 0), nn.SELU())
        self.deconv3 = nn.Sequential(nn.ConvTranspose2d(256, 64, 2, 2, 1, 1), nn.SELU())
        self.deconv2 = nn.Sequential(nn.ConvTranspose2d(128, 32, 3, 2, 1, 1), nn.SELU())
        self.deconv1 = nn.Sequential(nn.ConvTranspose2d(64, 3, 3, 1, 1, 0), nn.SELU())

    def forward(self, h1, h2, h3, h4):
        d4 = self.deconv4(h4)
        d3 = self.deconv3(torch.cat((d4, h3), dim=1))
        d2 = self.deconv2(torch.cat((d3, h2), dim=1))
        return self.deconv1(torch.cat((d2, h1), dim=1))


class MSCRED(nn.Module):
    def __init__(self, in_channels_encoder=3, in_channels_decoder=256, n=30):
        super().__init__()
        self.cnn_encoder = CnnEncoder(in_channels_encoder)
        self.conv_lstm = Conv_LSTM(n)
        self.cnn_decoder = CnnDecoder(in_channels_decoder)

    def forward(self, x):          # x: (5, 3, n, n),第 0 維是時間
        c1, c2, c3, c4 = self.cnn_encoder(x)
        h1, h2, h3, h4 = self.conv_lstm(c1, c2, c3, c4)
        return self.cnn_decoder(h1, h2, h3, h4)   # (1, 3, n, n)
