import torch.nn as nn

class Loss(nn.Module):
    def __init__(self, train_config):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()
    
    def forward(self, predictions, labels):
        return self.loss(predictions, labels)
    
def get_loss(train_config, device='cpu'):
    return Loss(train_config).to(device)


def preprocess_v1(data, labels=None, device='cpu'):
    B, nL, nH, nR, nP = data.size()

    data = data.permute(0, 4, 1, 2, 3) # B, nP, nL, nH, nR
    data = data.reshape((B*nP, nL*nH, nR)).to(device)
    if labels is None:
        return data
        
    labels = labels.reshape((B*nP,)).long().to(device)
    return data, labels

def preprocess_v2(data, labels=None, device='cpu'):
    B, nL, nH, nR, nP = data.size()
    data = data.to(device)
    if labels is None:
        return data
        
    labels = labels.reshape((B*nP,)).long().to(device)
    return data, labels   

# def preprocess_v2(data, labels, device='cpu'):
#     B, nL, nH, nR, nP = data.size()

#     data = data.permute(0, 4, 1, 2, 3) # B, nP, nL, nH, nR
#     data = data.reshape((B*nP*nL*nH, 1, nR)).to(device)

#     labels = labels.repeat(nL, nH, 1, 1).permute(2, 3, 0, 1)
#     labels = labels.reshape((B*nP*nL*nH,)).long().to(device)

#     return data, labels

# def preprocess_v3(data, labels, device='cpu'):
#     data = data[:, 0:1, :, :, :]
#     B, nL, nH, nR, nP = data.size()

#     data = data.permute(0, 4, 1, 2, 3) # B, nP, nL, nH, nR
#     data = data.reshape((B*nP, nL*nH, nR)).to(device)
#     labels = labels.reshape((B*nP,)).long().to(device)

#     return data, labels

def data_preprocess(data, labels=None, device='cpu'):
    """
    Please change the preprocess version here.
    """
    return preprocess_v2(data, labels=labels, device=device)


def compute_loss(model, data, labels, Loss, device='cpu'):

    data, labels = data_preprocess(data, labels, device=device)
    predictions = model(data)
    loss = Loss(predictions, labels)

    return loss