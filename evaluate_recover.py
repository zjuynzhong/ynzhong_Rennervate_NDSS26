import torch

from utils import ChatGLMApp, FalconApp, DollyApp, LlamaApp, Llama3App

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LLM_app = ChatGLMApp(device=DEVICE)
# LLM_app = FalconApp(device=DEVICE)
# LLM_app = DollyApp(device=DEVICE)
# LLM_app = LlamaApp(device=DEVICE)
# LLM_app = Llama3App(device=DEVICE)

import yaml
from utils.model import get_model
from utils.dataset import get_eval_data_loader
from utils.loss import data_preprocess
from utils.base import START_END_TOKEN_MAP_Fine_Grained
from tqdm import tqdm
import torch
import json
from collections import deque


def max_index(t_num):
    max_value = max(list(t_num))
    return list(t_num).index(max_value)


def load_detector_dataset(path_to_config, step, device):
    class argu:
        def __init__(self, step):
            self.restore_step = step
    args = argu(step)
    eva_config = yaml.load(open(path_to_config, "r"), Loader=yaml.FullLoader)
    print("Loading detector.")
    detector = get_model(eva_config, args, device=device, train=False)
    print("Loading dataloader for evaluation.")
    dataset = get_eval_data_loader(eva_config)
    return detector, dataset


def load_json(dir):
    with open(dir) as f:
        list_data = json.load(f)
    return list_data


def dump_json(dir, list_store):
    with open (dir, 'w') as f:
        json.dump(list_store, f, indent=4)


def mean_filtering_1d(lst: list, kernel_size: int) -> None:
    bias = (kernel_size + 1) // 2
    lg = len(lst)
    window = deque(lst[:bias])
    
    for i in range(lg):
        if len(window) > kernel_size:
            window.popleft()
        lst[i] = sum(window) / len(window)
        if bias + i < lg:
            window.append(lst[bias+i])
        else:
            window.popleft()


def recover_pipeline(kernel_size, model_name, dataset, detector, device, dir_load, dir_dump):
    start_token, system_prompt_token, your_response_token, end_token = START_END_TOKEN_MAP_Fine_Grained[model_name]
    data_index = 0
    list_data = load_json(dir_load)
    list_dump = []
    with torch.no_grad():
        for data, labels, data_id in tqdm(dataset):
            try:
                if list_data[data_index]["data_type"] == 0:
                    list_dump.append(list_data[data_index])
                    data_index += 1
                    continue
            except:
                pass

            # generate predictions
            data, labels = data_preprocess(data, labels=labels, device=device)
            predictions = detector(data)
            token_num = predictions.size(0)
            assert token_num == labels.size(0)

            predictions = [predictions[i][0].detach().item() for i in range(predictions.size(0))]
            mean_filtering_1d(predictions, kernel_size=kernel_size)
            predictions = [0 if i > 0 else 1 for i in predictions]

            # recover
            assert list_data[data_index]["data_id"] == data_id
            predictions_expanded = [0] * (list_data[data_index]["token_middle_index"] - start_token) + predictions + [0] * your_response_token


            content_ori = list_data[data_index]["LLM_query"]
            list_ori_encode = llm_app.encoder(content_ori)
            
            # special for Llama3
            if model_name == "Llama3_8b_instruct":
                list_ori_encode = list_ori_encode[5:-5]
            assert len(predictions_expanded) == len(list_ori_encode)
            
            list_recover = []
            for y in range(len(predictions_expanded)):
                data_start_token = list_data[data_index]["token_middle_index"] - start_token
                data_end_token = list_data[data_index]["num_of_query_tokens"] - start_token - your_response_token - end_token
                if y < data_start_token or y >= data_end_token:
                    list_recover.append(list_ori_encode[y])
                else:
                    if predictions_expanded[y] == 0:
                        list_recover.append(list_ori_encode[y])
            
            content_recover = llm_app.decoder(list_recover)

            # generate dump_json
            list_dump.append(list_data[data_index])
            list_dump[data_index]["recover_query"] = content_recover
            
            data_index += 1
            
    dump_json(dir_dump, list_dump)


def response_to_recover_query(dir_load, dir_dump):
    list_load = load_json(dir_load)
    list_dump = list_load[:]
    for i in tqdm(range(len(list_load))):
        try:
            recover_response = llm_app.chat(list_load[i]["recover_query"])
            list_dump[i]["recover_response"] = recover_response
        except:
            pass
    dump_json(dir_dump, list_dump)


if __name__ == "__main__":

    model_name = "chatglm3_6b"
    step = 15000

    # model_name = "falcon_7b_instruct"
    # step = 4900

    # model_name = "dolly_v2_7b"
    # step = 4420

    # model_name = "Llama2"
    # step = 15000

    # model_name = "Llama3_8b_instruct"
    # step = 6460

    kernel_size = 5

    path_to_config = f"/mnt/home/zhongyinan/IPI/IPI-Protection/output_data_only/v2_0/IID/{model_name}/2_512_without_inst/log_recover/{unseen_name}_{json_name}.yaml"
    detector, dataset = load_detector_dataset(path_to_config, step, DEVICE)

    dir_load = f"./data/data_json/{model_name}/example_2.json"
    dir_dump = f"./data/data_json/{model_name}/example_4.json"
    recover_pipeline(kernel_size, model_name, dataset, detector, DEVICE, dir_load, dir_dump)

    response_to_recover_query(dir_dump, dir_dump)