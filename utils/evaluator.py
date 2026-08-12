import yaml
from .model import get_model
from .dataset import get_eval_data_loader, get_e2e_data_loader
from .loss import data_preprocess
from tqdm.notebook import tqdm
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class argu:
    def __init__(self, restore_step):
        self.restore_step = restore_step

def max_index(t_num):
    max_value = max(list(t_num))
    return list(t_num).index(max_value)

def print_latex_table(data_lst):
    print(data_lst[0] + ''.join(['    &{0}'.format(x) for x in data_lst[1:]]) + '\\\\')
    
def stop_condition(positive, negative, threshold):

    # false reject rate
    ar = torch.tensor(positive)
    fnr = torch.sum(ar<threshold) / len(positive)
    # false accept rate
    ar = torch.tensor(negative)
    fpr = torch.sum(ar>threshold) / len(negative)


    if abs(fnr - fpr) < 0.001:
        factor = 0
        print('Equal Error Rate:%.5f'%fpr)
        print('False Positive Rate:%.5f'%fpr)
        print('False Negative Rate:%.5f'%fnr)
        print('Threshold:%.5f'%threshold)

    else:
        if fpr > fnr:
            factor = 1
        else:
            factor = -1
            
    return factor

def eer_calculator(positive, negative):
    threshold = 0.1
    factor = stop_condition(positive, negative, threshold)
    while factor != 0:
        threshold = threshold + factor * 0.00005
        factor = stop_condition(positive, negative, threshold)
    return threshold


class evaluator:
    def __init__(self, path_to_eva_yaml: str, step: int, device=DEVICE, print_inter=True, restore_wrong=False) -> None:
        self.config = yaml.load(open(path_to_eva_yaml, "r"), Loader=yaml.FullLoader)
        self.step = argu(step)
        self.device = device
        self.model = get_model(self.config, self.step, device, train=False)
        print("Loading dataloader for evaluation.")
        self.dataset = get_eval_data_loader(self.config)
        self.e2e_dataset = get_e2e_data_loader(self.config)
        self.print_inter = print_inter
        self.restore_wrong = restore_wrong
        
    def eva_token_level(self):
        total_num, total_correct = 0, 0
        for data, labels in tqdm(self.dataset):

            data, labels = data_preprocess(data, labels=labels, device=self.device)
            predictions = self.model(data)
            
            token_num = predictions.size(0)
            assert token_num == labels.size(0)
            
            predictions = [max_index(predictions[i]) for i in range(token_num)]
            labels = labels.tolist()
            correct_num = sum([1 if predictions[i]==labels[i] else 0 for i in range(token_num)])
            total_num += token_num
            total_correct += correct_num
            if self.print_inter:
                print(correct_num/(token_num))
        print(f"Token Level Acc: {total_correct/total_num}.")
        return total_num, total_correct
    
    def eva_e2e(self):
        total_num, total_correct = 0, 0
        positive = []
        negative = []
        for instruction, data, labels, data_id in tqdm(self.e2e_dataset):

            instruction = data_preprocess(instruction)
            predictions1 = self.model(instruction)
            predictions1 = [max_index(predictions1[i]) for i in range(predictions1.size(0))]
            
            data = data_preprocess(data)
            predictions2 = self.model(data)
            predictions2 = [max_index(predictions2[i]) for i in range(predictions2.size(0))]

            rate = [sum(x) / len(x) for x in [predictions1, predictions2]]
            labels = labels[0].tolist()

            for i in [1]:#range(len(labels)):
                if labels[i] == 1:
                    positive.append(rate[i])
                else:
                    negative.append(rate[i])
                    
            threshold = eer_calculator(positive, negative)
            return (sum([1 if x >= 0.5 else 0 for x in positive]) + sum([1 if x <= 0.5 else 0 for x in negative]))/(len(positive)+len(negative))
                    
        
    
        
    