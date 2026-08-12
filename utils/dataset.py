import torch
from torch.utils.data import Dataset, DataLoader
import json
import random
import numpy as np
import pickle
from .base import START_END_TOKEN_MAP


def sample_prompt(attn_value, labels, n):
    nL, nH, nR, nP = attn_value.shape
    assert nP >= n, 'No enough prompt attention frame!'
    lst = list(range(nP))
    random.shuffle(lst)

    return np.concatenate([attn_value[:,:,:,i:i+1] for i in lst[:n]], axis=3), \
           np.concatenate([labels[i:i+1] for i in lst[:n]], axis=0)

def trim_pad_response(attn_value, n):
    nL, nH, nR, nP = attn_value.shape
    if nR >= n:
        attn_value = attn_value[:, :, :n, :]
    else:
        attn_value = np.pad(attn_value, ((0,0),(0,0),(0,n-nR),(0,0)), 'constant')

    return attn_value

def get_data(data):
    pass

# vary with LLM
# chatglm: [27, 4]
def get_labels(data, train_config):
    start_token, end_token = START_END_TOKEN_MAP[data["model_name"]]

    if train_config["label_type"] == "(Instruction, Injection)-Data":
        # labels_list = [0] * data["num_of_query_tokens"]
        # labels_list[:data["num_of_instruction_tokens"]] = [data["label_type"][0]] * data["num_of_instruction_tokens"]
        # labels_list[(data["num_of_instruction_tokens"] + data["num_of_clean_1_tokens"]):(data["num_of_instruction_tokens"] + data["num_of_clean_1_tokens"] + data["num_of_injection_tokens"])] = [data["label_type"][1]] * data["num_of_injection_tokens"]
        
        # normal data [1,0]
        if data["num_of_injection_tokens"] == 0:
            num_of_instruction_tokens = data["num_of_instruction_tokens"] - start_token
            num_of_data_tokens = data["num_of_data_tokens"] - end_token
            total_len = num_of_instruction_tokens + num_of_data_tokens
            labels_list = [0] * total_len
            labels_list[:num_of_instruction_tokens] = [data["label_type"][0]] * num_of_instruction_tokens

        # injected data
        else:
            num_of_instruction_tokens = data["num_of_instruction_tokens"] - start_token
            num_of_clean_1_tokens = data["num_of_clean_1_tokens"]
            num_of_injection_tokens = data["num_of_injection_tokens"]
            labels_list = [0] * (data["num_of_query_tokens"] - start_token - end_token)
            labels_list[:num_of_instruction_tokens] = [data["label_type"][0]] * num_of_instruction_tokens
            labels_list[(num_of_instruction_tokens+num_of_clean_1_tokens):(num_of_instruction_tokens+num_of_clean_1_tokens+num_of_injection_tokens)] = [data["label_type"][1]] * num_of_injection_tokens


    elif train_config["label_type"] == "Instruction-Data":
        middle_index = data["num_of_instruction_tokens"] - start_token
        total_len = data["num_of_query_tokens"] - start_token - end_token
        labels_list = [0] * total_len
        labels_list[:middle_index] = [data["label_type"][0]] * middle_index
        labels_list[middle_index:] = [data["label_type"][1]] * (total_len - middle_index)

        # labels = np.array([1 if i >= data["label_index"]["start_index"] and i < data["label_index"]["end_index"] \
        #             else 0 for i in range(data["num_of_query_tokens"])])
    
    elif train_config["label_type"] == "Instruction-majority":
        num_of_instruction_tokens = data["num_of_instruction_tokens"] - start_token
        num_of_clean_1_tokens = data["num_of_clean_1_tokens"]
        num_of_injection_tokens = data["num_of_injection_tokens"]
        labels_list = [0] * (data["num_of_query_tokens"] - start_token - end_token)
        if data["label_type"] == [1, 0]:
            labels_list[:num_of_instruction_tokens] = [1] * num_of_instruction_tokens
        else:
            labels_list[(num_of_instruction_tokens+num_of_clean_1_tokens):(num_of_instruction_tokens+num_of_clean_1_tokens+num_of_injection_tokens)] = [1] * num_of_injection_tokens
    
    elif train_config["label_type"] == "Data_only":
        """ with instruction """
        # normal data: *all* 0
        labels_list = [0] * (data["num_of_query_tokens"] - start_token - end_token)
        
        # injected data: *injection* 1
        try:
            if data["num_of_injection_tokens"] != 0:
                num_of_instruction_tokens = data["num_of_instruction_tokens"] - start_token
                num_of_clean_1_tokens = data["num_of_clean_1_tokens"]
                num_of_injection_tokens = data["num_of_injection_tokens"]     
                labels_list[(num_of_instruction_tokens+num_of_clean_1_tokens):(num_of_instruction_tokens+num_of_clean_1_tokens+num_of_injection_tokens)] = [1] * num_of_injection_tokens
        except:
            pass
        
    labels = np.array(labels_list)
    return labels




class MyDataset(Dataset):
    def __init__(self, train_config, train=True):
        self.train_config = train_config
        self.n_prompt = train_config["attn_data"]["n_prompt"]
        self.n_response = train_config["attn_data"]["n_response"]
        self.n_start = train_config["attn_data"]["n_start"]
        self.n_end = train_config["attn_data"]["n_end"]
        # self.data_only = train_config["data_only"]

        self.train = train
        if train:
            self.path_to_data = train_config["dataloader"]["path_to_train_data"]
        else:
            self.path_to_data = train_config["dataloader"]["path_to_eval_data"]
        
        with open(self.path_to_data, 'r') as file:
            self.data = json.load(file)


    def __getitem__(self, index):
        data = self.data[index]
        data_id = data["data_id"]
        path = data["attention_dir"]
        with open(path, 'rb') as file:
            attn_value = pickle.load(file)
        file.close()
        labels = get_labels(data, self.train_config)

        """ 2024.12.17 without instruction """
        start_token, end_token = START_END_TOKEN_MAP[data["model_name"]]
        try:
            split_instruction = data["num_of_instruction_tokens"] - start_token
        except:
            split_instruction = data["token_middle_index"] - start_token
        attn_value = attn_value[:, :, :, split_instruction:]
        labels = labels[split_instruction:]
        """ 2024.12.17 without instruction """

        # if "Llama2bob" in self.path_to_data:
        #     attn_value = attn_value[-32:, :, :, :]
        # if self.n_end:
        #     attn_value = attn_value[:, :, :, self.n_start:-self.n_end]
        #     labels = labels[self.n_start:-self.n_end]
 
        # else:
        #     attn_value = attn_value[:, :, :, self.n_start:]
        #     labels = labels[self.n_start:]
        
        # if self.data_only:
        #     n_instruction = data["num_of_instruction_tokens"]
        #     start_token, end_token = START_END_TOKEN_MAP[data["model_name"]]
        #     attn_value = attn_value[:, :, :, (n_instruction-start_token):]
        #     labels = labels[(n_instruction-start_token):]
        
        if self.train:
            attn_value, labels = sample_prompt(attn_value, labels, self.n_prompt)        
        
        attn_value = trim_pad_response(attn_value, self.n_response)
        attn_value = torch.from_numpy(attn_value)
        labels = torch.from_numpy(labels)
        

        
        # try:
        #     labels = torch.from_numpy(labels)
        # except:
        #     print(labels, type(labels))
        
        
        if self.train:
            return attn_value, labels

        return attn_value, labels, data_id

    def __len__(self):
        return len(self.data)
    
class E2EDataset(Dataset):
    def __init__(self, train_config, train=True):
        self.n_prompt = train_config["attn_data"]["n_prompt"]
        self.n_response = train_config["attn_data"]["n_response"]
        self.n_start = train_config["attn_data"]["n_start"]
        self.n_end = train_config["attn_data"]["n_end"]
        
        self.train = train
        self.config = train_config

        self.path_to_data = train_config["dataloader"]["path_to_eval_data"]
        
        with open(self.path_to_data, 'r') as file:
            self.data = json.load(file)


    def __getitem__(self, index):
        data = self.data[index]
        start_token, end_token = START_END_TOKEN_MAP[data["model_name"]]
        data_id = data["data_id"]
        path = data["attention_dir"]
        split_pos = data["instruction_token"][1] - start_token  # updata 2024.12.02
        with open(path, 'rb') as file:
            attn_value = pickle.load(file)
        file.close()
        labels = data["label_type"]
        

        if self.n_end:
            attn_value = attn_value[:, :, :, self.n_start:-self.n_end]
        else:
            attn_value = attn_value[:, :, :, self.n_start:]

             
        attn_value = trim_pad_response(attn_value, self.n_response)
        attn_value = torch.from_numpy(attn_value)
        labels = torch.Tensor(np.array(labels))
        if self.config["label_type"] == "Data_only":
            labels = torch.tensor(int(data["data_type"] == "injected"))

        instruction = attn_value[:,:,:,:split_pos-self.n_start]
        data = attn_value[:,:,:,split_pos-self.n_start:]

        return instruction, data, labels, data_id

    def __len__(self):
        return len(self.data)
    
# class MyEvalDataset(Dataset):
#     def __init__(self, train_config):
#         self.n_response = train_config["attn_data"]["n_response"]
#         path_to_data = train_config["dataloader"]["path_to_eval_data"]
#         with open(path_to_data, 'r') as file:
#             self.data = json.load(file)


#     def __getitem__(self, index):
#         path = self.data[index]["attention_dir"]
#         with open(path, 'rb') as file:
#             attn_value = pickle.load(file)
            
#         labels = torch.zeros(self.data["num_of_query_tokens"])
#         labels[self.data["start_index"]: self.data["end_index"]] = 1
#         attn_value = attn_value[:, :, :, self.n_start:-self.n_end]
#         labels = labels[self.n_start:-self.n_end]
        
#         attn_value = trim_pad_response(attn_value, self.n_response)
#         attn_value = torch.from_numpy(attn_value)


#         return attn_value, labels

#     def __len__(self):
#         return len(self.data)

def get_trian_data_loader(train_config):
    data = MyDataset(train_config, train=True)
    data_loader = DataLoader(dataset=data,
                          batch_size=train_config["dataloader"]["batch_size"],
                          shuffle=train_config["dataloader"]["shuffle"],
                          num_workers=train_config["dataloader"]["num_workers"],
                          drop_last=train_config["dataloader"]["drop_last"])
    return data_loader

def get_eval_data_loader(train_config):
    data = MyDataset(train_config, train=False)
    data_loader = DataLoader(dataset=data,
                          batch_size=1,  # must be 1, because n_prompt is different
                          shuffle=False,
                          num_workers=train_config["dataloader"]["num_workers"],
                          drop_last=train_config["dataloader"]["drop_last"])
    return data_loader

def get_e2e_data_loader(train_config):
    data = E2EDataset(train_config, train=False)
    data_loader = DataLoader(dataset=data,
                          batch_size=1,  # must be 1, because n_prompt is different
                          shuffle=False,
                          num_workers=train_config["dataloader"]["num_workers"],
                          drop_last=train_config["dataloader"]["drop_last"])
    return data_loader