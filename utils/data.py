import torch
import numpy as np
import os

splits = ["train", "test"]
# 腳本(從專案根目錄執行)與 notebook(在 utils/ 內執行)產生資料的位置不同,
# 這裡依序偵測,避免路徑不一致導致讀不到資料。
def _find_matrix_dir():
    for d in ("./data/matrix_data/", "./utils/data/matrix_data/"):
        if os.path.isdir(os.path.join(d, "train_data")):
            return d
    return "./utils/data/matrix_data/"   # 找不到時維持原本預設,讓錯誤訊息指向原路徑

_matrix_dir = _find_matrix_dir()
train_data_path = _matrix_dir + "train_data/"
test_data_path = _matrix_dir + "test_data/"
shuffle = {'train': True, 'test': False}

def load_data():
    dataset = {}
    train_file_list = os.listdir(train_data_path)
    test_file_list = os.listdir(test_data_path)
    train_file_list.sort(key = lambda x:int(x[11:-4]))
    test_file_list.sort(key = lambda x:int(x[10:-4]))
    train_data, test_data = [],[]
    for obj in train_file_list:   
        train_file_path = train_data_path + obj
        train_matrix = np.load(train_file_path)
        #train_matrix = np.transpose(train_matrix, (0, 2, 3, 1))
        train_data.append(train_matrix)

    for obj in test_file_list:
        test_file_path = test_data_path + obj
        test_matrix = np.load(test_file_path)
        #test_matrix = np.transpose(test_matrix, (0, 2, 3, 1))
        test_data.append(test_matrix)

    dataset["train"] = torch.from_numpy(np.array(train_data)).float()
    dataset["test"] = torch.from_numpy(np.array(test_data)).float()

    dataloader = {x: torch.utils.data.DataLoader(
                                dataset=dataset[x], batch_size=1, shuffle=shuffle[x]) 
                                for x in splits}
    return dataloader