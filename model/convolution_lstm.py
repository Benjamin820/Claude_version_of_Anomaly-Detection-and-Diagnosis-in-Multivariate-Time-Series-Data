import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    """論文 Eq.3 的 ConvLSTM cell(含 peephole)。

    與原專案的差異:
    - peephole 權重 Wci/Wcf/Wco 改成 nn.Parameter(原本是 torch.zeros 的普通 tensor,不會被訓練)
    - 不再寫死 cuda/cpu,state 跟著輸入的 device 走
    """

    def __init__(self, input_channels, hidden_channels, kernel_size, shape):
        super().__init__()
        self.hidden_channels = hidden_channels
        pad = (kernel_size - 1) // 2
        H, W = shape

        def conv(cin, bias):
            return nn.Conv2d(cin, hidden_channels, kernel_size, 1, pad, bias=bias)

        self.Wxi, self.Whi = conv(input_channels, True), conv(hidden_channels, False)
        self.Wxf, self.Whf = conv(input_channels, True), conv(hidden_channels, False)
        self.Wxc, self.Whc = conv(input_channels, True), conv(hidden_channels, False)
        self.Wxo, self.Who = conv(input_channels, True), conv(hidden_channels, False)

        # peephole:與 feature map 同尺寸的逐元素權重(Hadamard product)
        self.Wci = nn.Parameter(torch.zeros(1, hidden_channels, H, W))
        self.Wcf = nn.Parameter(torch.zeros(1, hidden_channels, H, W))
        self.Wco = nn.Parameter(torch.zeros(1, hidden_channels, H, W))

    def forward(self, x, h, c):
        i = torch.sigmoid(self.Wxi(x) + self.Whi(h) + c * self.Wci)
        f = torch.sigmoid(self.Wxf(x) + self.Whf(h) + c * self.Wcf)
        c_new = f * c + i * torch.tanh(self.Wxc(x) + self.Whc(h))
        o = torch.sigmoid(self.Wxo(x) + self.Who(h) + c_new * self.Wco)
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class ConvLSTM(nn.Module):
    """單層 ConvLSTM,沿時間軸逐步遞迴。

    輸入  x_seq: (T, C, H, W),第 0 維是時間(T=5)
    輸出  (T, hidden, H, W),每個時間步的 hidden state(給 attention 用)
    """

    def __init__(self, input_channels, hidden_channels, kernel_size, shape):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.shape = shape
        self.cell = ConvLSTMCell(input_channels, hidden_channels, kernel_size, shape)

    def forward(self, x_seq):
        T = x_seq.size(0)
        H, W = self.shape
        h = x_seq.new_zeros(1, self.hidden_channels, H, W)
        c = x_seq.new_zeros(1, self.hidden_channels, H, W)
        hs = []
        for t in range(T):
            h, c = self.cell(x_seq[t:t + 1], h, c)   # 每一步用該時間步自己的輸入
            hs.append(h)
        return torch.cat(hs, dim=0)
