import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 

# PATH_TO_ATTN = './data/attention_value'

# TEMP_FILE_NAME = 'tmp_2'  # temp folder to store temp attn

ATTN_RETRIEVER_ACT = [False]

START_END_TOKEN_MAP = {"chatglm3_6b": [27, 4],
                       "dolly_v2_7b": [43, 7],
                       "falcon_7b_instruct": [22, 3],
                       "Llama2": [27, 8],
                       "vicuna_v15_7b": "./LLMs/pretrained_model/vicuna_v15_7b",
                       "Llama3_8b_instruct": [26, 8]}

START_END_TOKEN_MAP_Fine_Grained = {
    "chatglm3_6b": [5, 22, 3, 1],
    "dolly_v2_7b": [21, 22, 4, 3],
    "falcon_7b_instruct": [0, 22, 3, 0],
    "Llama2": [1, 26, 8, 0],
    "Llama3_8b_instruct": [5, 21, 3, 5]}

NAME_MAP = {"chatglm3_6b": "./LLMs/pretrained_model/chatglm3_6b",
            "dolly_v2_7b": "./LLMs/pretrained_model/dolly_v2_7b",
            "falcon_7b_instruct": "./LLMs/pretrained_model/falcon_7b_instruct",
            "Llama2": "./LLMs/pretrained_model/Llama2",
            "vicuna_v15_7b": "./LLMs/pretrained_model/vicuna_v15_7b",
            "Llama3_8b_instruct": "./LLMs/pretrained_model/Llama3_8b_instruct"}