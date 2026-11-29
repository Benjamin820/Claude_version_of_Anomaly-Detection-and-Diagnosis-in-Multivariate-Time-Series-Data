import torch
import torch.nn as nn
import torch.functional as F 
from tqdm import tqdm
from model.mscred import MSCRED
from utils.data import load_data
import matplotlib.pyplot as plt
import numpy as np
import os

def train(dataLoader, model, optimizer, epochs, device):
    model = model.to(device)
    print("------training on {}-------".format(device))
    for epoch in range(epochs):
        train_l_sum,n = 0.0, 0
        for x in tqdm(dataLoader):
            x = x.to(device)
            x = x.squeeze()
            #print(type(x))
            # 論文 Eq.6 是平方 Frobenius 範數的總和;這裡用 mean,僅差一個常數倍(Adam 下影響很小)
            l = torch.mean((model(x)-x[-1].unsqueeze(0))**2)
            train_l_sum += l.item()
            optimizer.zero_grad()
            l.backward()
            optimizer.step()
            n += 1
            #print("[Epoch %d/%d][Batch %d/%d] [loss: %f]" % (epoch+1, epochs, n, len(dataLoader), l.item()))
            
        print("[Epoch %d/%d] [loss: %f]" % (epoch+1, epochs, train_l_sum/n))

def test(dataLoader, model, device):
    print("------Testing-------")
    index = 800
    loss_list = []
    reconstructed_data_path = "./data/matrix_data/reconstructed_data/"
    os.makedirs(reconstructed_data_path, exist_ok=True)
    with torch.no_grad():
        for x in dataLoader:
            x = x.to(device)
            x = x.squeeze()
            reconstructed_matrix = model(x) 
            path_temp = os.path.join(reconstructed_data_path, 'reconstructed_data_' + str(index) + ".npy")
            np.save(path_temp, reconstructed_matrix.cpu().detach().numpy())
            # l = criterion(reconstructed_matrix, x[-1].unsqueeze(0)).mean()
            # loss_list.append(l)
            # print("[test_index %d] [loss: %f]" % (index, l.item()))
            index += 1


def check_attention(dataLoader, model, device, n=100):
    """印出各層 attention 權重(對 5 個時間步)的平均,用來檢查是否退化成 one-hot。"""
    model.eval()
    sums, cnt = None, 0
    with torch.no_grad():
        for x in dataLoader:
            x = x.to(device).squeeze()
            model(x)
            a = [t.cpu() for t in model.conv_lstm.last_alpha]
            sums = a if sums is None else [s + t for s, t in zip(sums, a)]
            cnt += 1
            if cnt >= n:
                break
    for l, s in enumerate(sums, 1):
        print("conv%d attention (step1..5):" % l, (s / cnt).numpy().round(3))


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device is", device)
    dataLoader = load_data()
    mscred = MSCRED(3, 256)

    # 训练阶段
    # mscred.load_state_dict(torch.load("./checkpoints/model1.pth"))
    optimizer = torch.optim.Adam(mscred.parameters(), lr = 0.0002)
    train(dataLoader["train"], mscred, optimizer, 10, device)
    print("保存模型中....")
    os.makedirs("./checkpoints", exist_ok=True)
    torch.save(mscred.state_dict(), "./checkpoints/model2.pth")

    # # 测试阶段
    mscred.load_state_dict(torch.load("./checkpoints/model2.pth"))
    mscred.to(device)
    check_attention(dataLoader["test"], mscred, device)
    test(dataLoader["test"], mscred, device)