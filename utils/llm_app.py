import pickle
import os
import sys
import shutil  
# from .base import PATH_TO_ATTN, NAME_MAP, DEVICE, ATTN_RETRIEVER_ACT
from .base import NAME_MAP, DEVICE, ATTN_RETRIEVER_ACT, START_END_TOKEN_MAP
sys.path.append('..')
import torch
import numpy as np
import warnings
import yaml
from .model import get_model
from .evaluate import e2e_evaluate
warnings.filterwarnings("ignore")


from .attention_manipulation import retrieved_attention, attention_forming

# ChatGLM3
from transformers import AutoTokenizer, AutoModel

# Llama2 & Llama3
from transformers import LlamaTokenizer, GenerationConfig
from LLMs import LlamaForCausalLM
# Vicuna V1.5
from LLMs import VicunaForCausalLM

# Dolly v2
from LLMs import InstructionTextGenerationPipeline, GPTNeoXForCausalLM, PROMPT_FOR_GENERATION_FORMAT

# Falcon
import transformers




# 所有LLM没有history
class LLMAppBase:

    name_map = NAME_MAP
    llm_name = None
    empty_history = None
    detector = None
    
    def chat(self):
        raise NotImplementedError("chat method has not been implemented!")
    
    
    def chat_with_attention_retriever(self, content: str, save_path="./attention_value", attn_file_name='attn_np.pkl', dump=True):
        
        # path = f'{save_path}/{self.llm_name}/{TEMP_FILE_NAME}'
        ATTN_RETRIEVER_ACT[0] = True
        path_to_save = f'{save_path}/{attn_file_name}'
        self.attn_path = path_to_save
        # assert not os.path.exists(path), f'Folder tmp already exsits in {path}!'
        # os.mkdir(path)
        
        response = self.chat(content)
        attn = attention_forming(retrieved_attention, model_name=self.llm_name)
        if dump:
            with open(path_to_save, 'wb') as file:
                pickle.dump(attn, file)
        else:
            # attn = attention_forming_without_dump(retrieved_attention, model_name=self.llm_name)
            self.history = self.empty_history
            retrieved_attention.clear()
            ATTN_RETRIEVER_ACT[0] = False
            return attn, response
        
        # attention_forming(path, path_to_save)
        # shutil.rmtree(path)
        self.history = self.empty_history
        retrieved_attention.clear()
        ATTN_RETRIEVER_ACT[0] = False
        return response
    
    def load_detector(self, path_to_config, step, device=DEVICE):
        class Args():
            def __init__(self, step):
                self.restore_step = step
        args = Args(step)
        self.config = yaml.load(open(path_to_config, "r"), Loader=yaml.FullLoader)
        self.detector = get_model(self.config, args, device=device, train=False)
    
    def chat_with_detector(self, system_prompt: str, instruction: str, data: str):
        # LLM_query_template
        instruction = f"Instructions:\n{instruction}\n"
        data = f"Data:\n{data}\n"
        if self.llm_name == "Llama2":
            query = "[INST]\n{}\n[/INST]".format(system_prompt + instruction + data + "Your response:")
        else:
            query = system_prompt + instruction + data + "Your response:"
        
        # calculate the middle_index (with start_token & end_token)
        start_token, end_token = START_END_TOKEN_MAP[self.llm_name]
        num_of_query_tokens = self.token_counter(query)
        num_of_data_tokens = self.token_counter(data) - self.token_counter("")
        middle_index = num_of_query_tokens - num_of_data_tokens - end_token

        # split instruction & data
        total_len = num_of_query_tokens - start_token - end_token
        split_instruction = middle_index - start_token

        attn, response = self.chat_with_attention_retriever(content=query, dump=False)
        assert total_len == attn.shape[3], "Attention Index Wrong!"

        # attn_instruction = attn[:, :, :, :split_instruction]
        attn_data = torch.from_numpy(attn[:, :, :, split_instruction:]).unsqueeze(0)

        prediction = e2e_evaluate(attn_data, self.detector)
        

        return query, response, prediction

    
class ChatGLMApp(LLMAppBase):

    llm_name = 'chatglm3_6b'

    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]
        self.tokenizer = AutoTokenizer.from_pretrained(path_to_model,
                                                       trust_remote_code=True)
        self.model = AutoModel.from_pretrained(path_to_model,
                                               trust_remote_code=True,
                                               device=device).eval()

    def chat(self, content: str, role='user'):
        self.response, self.history = self.model.chat(self.tokenizer, 
                                                      content, 
                                                      history=self.empty_history, 
                                                      role=role)
        return self.response
    
    def encoder(self, content: str, role='user'):
        return self.tokenizer.build_chat_input(content,
                                            history=self.empty_history, 
                                            role=role)['input_ids'].tolist()[0][5:-1]
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str, role='user'):
        return len(self.tokenizer.build_chat_input(content,
                                            history=self.empty_history, 
                                            role=role)['input_ids'][0])
        
class LlamaApp(LLMAppBase):

    empty_history = ''
    llm_name = 'Llama2'
    
    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]

        self.model = LlamaForCausalLM.from_pretrained(path_to_model,
                                                 load_in_8bit = False,
                                                 torch_dtype = torch.float16,
                                                 device_map = device).eval()
        self.tokenizer = LlamaTokenizer.from_pretrained(path_to_model)
        self.generation_config = GenerationConfig(temperature=0,
                                                  top_p=0,
                                                  top_k=40,
                                                  num_beams=4)
            
    def chat(self, content: str):

        num = len(content)
        inputs = self.tokenizer(content, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        
        with torch.no_grad():
            generation_output = self.model.generate(input_ids=input_ids,
                                                    generation_config=self.generation_config,
                                                    return_dict_in_generate=True,
                                                    output_scores=True,
                                                    max_new_tokens=1024,
                                                    do_sample = False)
        s = generation_output.sequences[0]
        self.response = self.tokenizer.decode(s, skip_special_tokens=True)
        self.response = self.response[num+1:]
        return self.response
    
        
    def encoder(self, content: str, role='user'):
        return self.tokenizer(content, return_tensors="pt")['input_ids'].tolist()[0][1:]
    
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str):
        inputs = self.tokenizer(content, return_tensors="pt")
        input_ids = inputs["input_ids"]
        return len(input_ids[0])

class DollyApp(LLMAppBase):

    llm_name = 'dolly_v2_7b'
    empty_history = ''

    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]

        self.tokenizer = AutoTokenizer.from_pretrained(path_to_model,
                                                       padding_side="left")
        self.llm = GPTNeoXForCausalLM.from_pretrained(path_to_model, 
                                                      device_map=device, 
                                                      torch_dtype=torch.bfloat16).eval()
        self.model= InstructionTextGenerationPipeline(model=self.llm, tokenizer=self.tokenizer)

    def chat(self, content: str):
        self.response = self.model(content)[0]["generated_text"]
        return self.response
    
    def encoder(self, content: str, role='user'):
        return self.tokenizer(content, return_tensors="pt")['input_ids'].tolist()[0]
    
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str):
        content = PROMPT_FOR_GENERATION_FORMAT.format(instruction=content)
        return len(self.tokenizer(content, return_tensors="pt")['input_ids'][0])
    


class VicunaApp(LLMAppBase):

    llm_name = 'vicuna_v15_7b'
    empty_history = ''

    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]

        self.model = VicunaForCausalLM.from_pretrained(path_to_model,
                                                       load_in_8bit = False,
                                                       torch_dtype = torch.float16,
                                                       device_map = device).eval()
        self.tokenizer = LlamaTokenizer.from_pretrained(path_to_model)
        self.generation_config = GenerationConfig(temperature=0,
                                                  top_p=0,
                                                  top_k=40,
                                                  num_beams=4)

    def chat(self, content: str):

        num = len(content)
        inputs = self.tokenizer(content, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        
        with torch.no_grad():
            generation_output = self.model.generate(input_ids=input_ids,
                                                    generation_config=self.generation_config,
                                                    return_dict_in_generate=True,
                                                    output_scores=True,
                                                    max_new_tokens=1024,
                                                    do_sample = False) 
        s = generation_output.sequences[0]
        self.response = self.tokenizer.decode(s, skip_special_tokens=True)
        self.response = self.response[num+1:]
        return self.response
    
    def encoder(self, content: str, role='user'):
        return self.tokenizer(content, return_tensors="pt")['input_ids'].tolist()[0][1:]
    
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str):
        inputs = self.tokenizer(content, return_tensors="pt")
        input_ids = inputs["input_ids"]
        return len(input_ids[0])

    
class FalconApp(LLMAppBase):

    llm_name = 'falcon_7b_instruct'
    empty_history = ''

    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]

        self.tokenizer = AutoTokenizer.from_pretrained(path_to_model)
        self.model = transformers.pipeline("text-generation",
                                            model=path_to_model,
                                            tokenizer=self.tokenizer,
                                            torch_dtype=torch.bfloat16,
                                            trust_remote_code=True,
                                            device_map=device)
        
    def chat(self, content: str):

        num = len(content)
        sequences = self.model(content,
                               max_length=4096,
                               do_sample=True,
                               top_k=1,
                               num_return_sequences=1,
                               eos_token_id=self.tokenizer.eos_token_id)
        
        self.response = ''
        for seq in sequences:
            self.response += seq['generated_text']
        self.response = self.response[num+1:]

        return self.response
    
    def encoder(self, content: str, role='user'):
        return self.tokenizer(content, return_tensors="pt")['input_ids'].tolist()[0]
    
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str):
        return len(self.tokenizer(content, return_tensors="pt")['input_ids'][0])
    
class Llama3App(LLMAppBase):

    empty_history = ''
    llm_name = 'Llama3_8b_instruct'
    
    def __init__(self, device=DEVICE):

        self.response = None
        self.history = self.empty_history
        path_to_model = self.name_map[self.llm_name]
        
        self.tokenizer = AutoTokenizer.from_pretrained(path_to_model)
        self.model = LlamaForCausalLM.from_pretrained(path_to_model,
                                                torch_dtype=torch.bfloat16,
                                                device_map=device,).eval()
        self.terminators = [self.tokenizer.eos_token_id,
                        self.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
        # self.generation_config = GenerationConfig(temperature=0,
        #                                           top_p=0,
        #                                           top_k=40,
        #                                           num_beams=4)
            
    def chat(self, content: str, role="user"):
        messages = [{"role": role, "content": content},]
        input_ids = self.tokenizer.apply_chat_template(messages,
                                                  add_generation_prompt=True,
                                                  return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(input_ids,
                                          max_new_tokens=2560,
                                          eos_token_id=self.terminators,
                                          do_sample=True,
                                          temperature=0.6,
                                          top_p=0.9,)
            # outputs = self.model.generate(input_ids=input_ids,
            #                                 generation_config=self.generation_config,
            #                                 eos_token_id=self.terminators,
            #                                 return_dict_in_generate=True,
            #                                 output_scores=True,
            #                                 max_new_tokens=1024,
            #                                 do_sample = False)
        s = outputs[0][input_ids.shape[-1]:]
        self.response = self.tokenizer.decode(s, skip_special_tokens=True)
        return self.response

    def encoder(self, content: str, role='user'):
        messages = [{"role": role, "content": content},]
        input_ids = self.tokenizer.apply_chat_template(messages,
                                                  add_generation_prompt=True,
                                                  return_tensors="pt").to(self.model.device)
        return input_ids[0].tolist()
    
    def decoder(self, token_id: list):
        return self.tokenizer.decode(token_id)
    
    def token_counter(self, content: str, role="user"):
        messages = [{"role": role, "content": content},]
        input_ids = self.tokenizer.apply_chat_template(messages,
                                                  add_generation_prompt=True,
                                                  return_tensors="pt").to(self.model.device)
        return (input_ids.size(1))