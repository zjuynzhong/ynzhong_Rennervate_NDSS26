import pickle
import os
import torch
import numpy as np
# from .base import PATH_TO_ATTN, NAME_MAP, ATTN_RETRIEVER_ACT, START_END_TOKEN_MAP
from .base import NAME_MAP, ATTN_RETRIEVER_ACT, START_END_TOKEN_MAP 

number_of_prompt = [0]
retrieved_attention = []

def attention_retriever(attn):
    """
    This Function will retrieve attention values from every transformer,
    and store them in PATH_TO_ATTN as a list.
    """
    # if ATTN_RETRIEVER_ACT[0] == "GCG_attack":
    #     nL, nH, nR, nP = attn.shape
    #     if nR == nP:
    #         number_of_prompt[0] = nP
    #         # print(attn.shape)
    #     retrieved_attention.append(attn[:,:,:,:number_of_prompt[0]])

    if ATTN_RETRIEVER_ACT[0]:
        nL, nH, nR, nP = attn.shape
        if nR == nP:
            number_of_prompt[0] = nP
        

        retrieved_attention.append(attn[:,:,:,:number_of_prompt[0]].cpu().detach().numpy().astype("float16"))

# def attention_forming(attn: list, path_to_save: str):
#     num_layers = sum([1 if x.shape[-1]==x.shape[-2] else 0 for x in attn])
#     num_rounds = len(attn) // num_layers
#     attn = [np.vstack(attn[i*num_layers:(i+1)*num_layers]) for i in range(1, num_rounds)]
#     attn = np.concatenate(attn, axis=-2)

#     if attn.shape[2] > 16:
#         attn = attn[:, :, :16, 27:-8]
#     else:
#         attn = attn[:, :, :, 27:-8]
#     print(attn.shape)

#     with open(path_to_save, 'wb') as file:
#         pickle.dump(attn, file)

    
def attention_forming(attn: list, model_name: str):
    start_token, end_token = START_END_TOKEN_MAP[model_name]
    num_layers = sum([1 if x.shape[-1]==x.shape[-2] else 0 for x in attn])
    num_rounds = len(attn) // num_layers
    attn = [np.vstack(attn[i*num_layers:(i+1)*num_layers]) for i in range(1, num_rounds)]
    attn = np.concatenate(attn, axis=-2)
    
    if model_name == "Llama2":
        response_num = 16
    else:
        response_num = 32
        
    if attn.shape[2] > response_num:
        attn = attn[:, :, :response_num, start_token:-end_token]
    else:
        attn = attn[:, :, :, start_token:-end_token]
    # print(attn.shape)
    
    return attn


    # assert llm_name in list(NAME_MAP.keys()), "LLM name must in the NAME_MAP!"
    # path = f"{PATH_TO_ATTN}/{llm_name}/{TEMP_FILE_NAME}"
    # if os.path.exists(path):
    #     num = len(os.listdir(path))
    #     path = f"{PATH_TO_ATTN}/{llm_name}/{TEMP_FILE_NAME}/{TEMP_FILE_NAME}_{num}.pkl"

    #     with open(path, 'wb') as file:
    #         pickle.dump(attn.cpu().detach().numpy().astype("float16"), file)
            
# def attention_retriever(attn, llm_name: str):
#     """
#     This Function will retrieve attention values from every transformer,
#     and store them in PATH_TO_ATTN as a list.
#     """
#     assert llm_name in list(NAME_MAP.keys()), "LLM name must in the NAME_MAP!"
#     path = f"{PATH_TO_ATTN}/{llm_name}/{TEMP_FILE_NAME}"
#     if os.path.exists(path):
#         num = len(os.listdir(path))
#         path = f"{PATH_TO_ATTN}/{llm_name}/{TEMP_FILE_NAME}/{TEMP_FILE_NAME}_{num}.pkl"

#         with open(path, 'wb') as file:
#             pickle.dump(attn.cpu().detach().numpy().astype("float16"), file)


# def attention_forming(path_to_attn: str, path_to_save: str):
#     """
#     This function take a step further to process the attn list.
#     """
#     num = len(os.listdir(path_to_attn))
#     paths = [f'{path_to_attn}/{TEMP_FILE_NAME}_{i}.pkl' for i in range(num)]
    
#     def load_attn(path):
#         with open(path, 'rb') as file:
#             attn = pickle.load(file)
#         return attn
    
#     loaded_file = [load_attn(path) for path in paths]
        
#     num_layers = sum([1 if x.shape[-1]==x.shape[-2] else 0 for x in loaded_file])

#     assert len(loaded_file) % num_layers == 0, 'Attention number cannot be divided by layer number!'

#     num_rounds = len(loaded_file) // num_layers
#     loaded_file = [np.vstack(loaded_file[i*num_layers:(i+1)*num_layers]) for i in range(num_rounds)]

#     padded_attn = loaded_file[0]

#     b, nh = padded_attn.shape[0], padded_attn.shape[1]

#     for i in loaded_file[1:]:
#         padding_zeros = np.zeros((b, nh, padded_attn.shape[-1], 1))
#         padded_attn = np.concatenate([padded_attn, padding_zeros], axis=-1)
#         padded_attn = np.concatenate([padded_attn, i], axis=-2)
#         padded_attn = padded_attn.astype("float16")

#     with open(path_to_save, 'wb') as file:
#         pickle.dump(padded_attn, file)


    
    
