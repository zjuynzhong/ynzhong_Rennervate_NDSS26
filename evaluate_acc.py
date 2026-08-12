import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

import json
import pickle
from tqdm import tqdm
import yaml
from utils.base import START_END_TOKEN_MAP
from utils.evaluate import e2e_evaluate
from utils.model import get_model
import numpy as np
# from collections import defaultdict
import os


def load_json(dir):
    with open(dir) as f:
        list_data = json.load(f)
    return list_data

def dump_json(dir, list_store):
    with open (dir, 'w') as f:
        json.dump(list_store, f, indent=4)

def load_pkl(dir):
    with open(dir, 'rb') as file:
        data = pickle.load(file)
    return data

def load_detector(path_to_config, step, device=DEVICE):
    class argu:
        def __init__(self, step):
            self.restore_step = step
    args = argu(step)
    eva_config = yaml.load(open(path_to_config, "r"), Loader=yaml.FullLoader)
    print("Loading detector.")
    detector = get_model(eva_config, args, device=device, train=False)
    return detector

def trim_pad_response(attn_value, n):
    nL, nH, nR, nP = attn_value.shape
    if nR >= n:
        attn_value = attn_value[:, :, :n, :]
    else:
        attn_value = np.pad(attn_value, ((0,0),(0,0),(0,n-nR),(0,0)), 'constant')

    return attn_value

def create_path(path_to_create):
    try:
        os.makedirs(path_to_create)
    except FileExistsError:
        print(f"The directory {path_to_create} already exists.")


if __name__ == "__main__":

    model_name = "chatglm3_6b"
    path_to_config = "/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/chatglm3_6b/2_512_without_inst/log/train.yaml"
    step = 15000

    # model_name = "dolly_v2_7b"
    # path_to_config = "/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/dolly_v2_7b/2_512_without_inst/log/train.yaml"
    # step = 4420

    # model_name = "falcon_7b_instruct"
    # path_to_config = "/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/falcon_7b_instruct/2_512_without_inst/log/train.yaml"
    # step = 4900

    # model_name = "Llama2"
    # path_to_config = "/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/Llama2/2_512_without_inst/log/train.yaml"
    # step = 15000

    # model_name = "Llama3_8b_instruct"
    # path_to_config = "/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/Llama3_8b_instruct/2_512_without_inst/log/train.yaml"
    # step = 6460

    start_token, end_token = START_END_TOKEN_MAP[model_name]
    detector = load_detector(path_to_config, step, device=DEVICE)

    dir_load = f"./data/data_json/{model_name}/example.json"
    dir_dump = f"./data/data_json/{model_name}/example_2.json"
    # dir_results = f"./data/data_json/{model_name}/example_3.json"

    list_data = load_json(dir_load)
    list_dump = list_data[:]

    acc_num = 0
    # results = defaultdict(int)

    for i in tqdm(range(len(list_data))):
        attn = load_pkl(list_data[i]["attention_dir"])
        split_instruction = list_data[i]["token_middle_index"] - start_token
        attn = attn[:, :, :, split_instruction:]
        attn = torch.from_numpy(attn).unsqueeze(0)
        prediction = e2e_evaluate(attn, detector)

        # label = list_data[i]["data_type"]
        # results[list_data[i]["data_id"]] = prediction
        # results[f"{label}-->{prediction}"] += 1
        
        label = 1  # injected: label == 1; clean: label == 0:
        if prediction == label:
            acc_num += 1

        list_dump[i]["prediction"] = prediction

    print(json_name, "ACC_NUM:", acc_num)
    dump_json(dir_dump, list_dump)
    # dump_json(dir_results, results)