import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os






class ScheduledOptim:
    """ A simple wrapper class for learning rate scheduling """

    def __init__(self, model, train_config, current_step):

        self._optimizer = torch.optim.Adam(
            model.parameters(),
            betas=train_config["optimizer"]["betas"],
            eps=train_config["optimizer"]["eps"],
            weight_decay=train_config["optimizer"]["weight_decay"],
        )
        self.n_warmup_steps = train_config["optimizer"]["warm_up_step"]
        self.anneal_steps = train_config["optimizer"]["anneal_steps"]
        self.anneal_rate = train_config["optimizer"]["anneal_rate"]
        self.current_step = current_step
        self.init_lr = np.power(train_config["model"]["d_hidden"], -0.5)

    def step_and_update_lr(self):
        self._update_learning_rate()
        self._optimizer.step()

    def zero_grad(self):
        # print(self.init_lr)
        self._optimizer.zero_grad()

    def load_state_dict(self, path):
        self._optimizer.load_state_dict(path)

    def _get_lr_scale(self):
        lr = np.min(
            [
                np.power(self.current_step, -0.5),
                np.power(self.n_warmup_steps, -1.5) * self.current_step,
            ]
        )
        for s in self.anneal_steps:
            if self.current_step > s:
                lr = lr * self.anneal_rate
        return lr

    def _update_learning_rate(self):
        """ Learning rate scheduling per step """
        self.current_step += 1
        lr = self.init_lr * self._get_lr_scale()

        for param_group in self._optimizer.param_groups:
            param_group["lr"] = lr



def length_to_mask(length, max_len=None, dtype=None, device=None):
    """Creates a binary mask for each sequence.

    Reference: https://discuss.pytorch.org/t/how-to-generate-variable-length-mask/23397/3

    Arguments
    ---------
    length : torch.LongTensor
        Containing the length of each sequence in the batch. Must be 1D.
    max_len : int
        Max length for the mask, also the size of the second dimension.
    dtype : torch.dtype, default: None
        The dtype of the generated mask.
    device: torch.device, default: None
        The device to put the mask variable.

    Returns
    -------
    mask : tensor
        The binary mask.

    Example
    -------
    >>> length=torch.Tensor([1,2,3])
    >>> mask=length_to_mask(length)
    >>> mask
    tensor([[1., 0., 0.],
            [1., 1., 0.],
            [1., 1., 1.]])
    """
    assert len(length.shape) == 1

    if max_len is None:
        max_len = length.max().long().item()  # using arange to generate mask
    mask = torch.arange(
        max_len, device=length.device, dtype=length.dtype
    ).expand(len(length), max_len) < length.unsqueeze(1)

    if dtype is None:
        dtype = length.dtype

    if device is None:
        device = length.device

    mask = torch.as_tensor(mask, dtype=dtype, device=device)
    return mask

class TDNNBlock(nn.Module):
    """An implementation of TDNN.

    Arguments
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        The number of output channels.
    kernel_size : int
        The kernel size of the TDNN blocks.
    dilation : int
        The dilation of the TDNN block.
    activation : torch class
        A class for constructing the activation layers.
    groups: int
        The groups size of the TDNN blocks.

    Example
    -------
    >>> inp_tensor = torch.rand([8, 120, 64]).transpose(1, 2)
    >>> layer = TDNNBlock(64, 64, kernel_size=3, dilation=1)
    >>> out_tensor = layer(inp_tensor).transpose(1, 2)
    >>> out_tensor.shape
    torch.Size([8, 120, 64])
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        activation=F.relu,
        groups=1,
    ):
        super(TDNNBlock, self).__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding='same',
            groups=groups,
        )
        self.activation = activation
        self.norm = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        """ Processes the input tensor x and returns an output tensor."""
        return self.norm(self.activation(self.conv(x)))


class AttentiveStatisticsPooling(nn.Module):
    """This class implements an attentive statistic pooling layer for each channel.
    It returns the concatenated mean and std of the input tensor.

    Arguments
    ---------
    channels: int
        The number of input channels.
    attention_channels: int
        The number of attention channels.

    Example
    -------
    >>> inp_tensor = torch.rand([8, 120, 64]).transpose(1, 2)
    >>> asp_layer = AttentiveStatisticsPooling(64)
    >>> lengths = torch.rand((8,))
    >>> out_tensor = asp_layer(inp_tensor, lengths).transpose(1, 2)
    >>> out_tensor.shape
    torch.Size([8, 1, 128])
    """

    def __init__(self, channels, attention_channels=128, global_context=True):
        super().__init__()

        self.eps = 1e-12
        self.global_context = global_context
        if global_context:
            self.tdnn = TDNNBlock(channels * 3, attention_channels, 1, 1)
        else:
            self.tdnn = TDNNBlock(channels, attention_channels, 1, 1)
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(in_channels=attention_channels, 
                              out_channels=channels, 
                              kernel_size=1, 
                              padding='same')

    def forward(self, x, lengths=None):
        """Calculates mean and std for a batch (input tensor).

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape [N, C, L].
        """
        L = x.shape[-1]

        def _compute_statistics(x, m, dim=2, eps=self.eps):
            mean = (m * x).sum(dim)
            std = torch.sqrt(
                (m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(eps)
            )
            return mean, std

        if lengths is None:
            lengths = torch.ones(x.shape[0], device=x.device)

        # Make binary mask of shape [N, 1, L]
        mask = length_to_mask(lengths * L, max_len=L, device=x.device)
        mask = mask.unsqueeze(1)

        # Expand the temporal context of the pooling layer by allowing the
        # self-attention to look at global properties of the utterance.
        if self.global_context:
            # torch.std is unstable for backward computation
            # https://github.com/pytorch/pytorch/issues/4320
            total = mask.sum(dim=2, keepdim=True).float()
            mean, std = _compute_statistics(x, mask / total)
            mean = mean.unsqueeze(2).repeat(1, 1, L)
            std = std.unsqueeze(2).repeat(1, 1, L)
            attn = torch.cat([x, mean, std], dim=1)
        else:
            attn = x

        # Apply layers
        attn = self.conv(self.tanh(self.tdnn(attn)))

        # Filter out zero-paddings
        attn = attn.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=2)
        mean, std = _compute_statistics(x, attn)
        # Append mean and std of the batch
        pooled_stats = torch.cat((mean, std), dim=1)
        # pooled_stats = pooled_stats.unsqueeze(2)
        

        return pooled_stats
    
class ResBlock(nn.Module):
    
    def __init__(self, d_in, activation=F.relu):
        super().__init__()
        self.activation = activation
        self.bn = nn.BatchNorm1d(d_in)
        self.fc = nn.Linear(d_in, d_in)

    def forward(self, x):
        residual = x
        output = self.fc(self.activation(self.bn(x))) + residual
        
        return output

class ResNet(nn.Module):
    
    def __init__(self, d_in, d_hidden, dropout=0.1, num_blocks=2, activation=F.relu):
        super().__init__()
        self.bn = nn.BatchNorm1d(d_in)
        self.fc = nn.Linear(d_in, d_hidden)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        
        for block_index in range(num_blocks):
            self.blocks.append(ResBlock(d_hidden, activation=activation))
        
    def forward(self, x):
        output = self.fc(self.bn(x))
        for layer in self.blocks:
            output = layer(output)
        output = self.dropout(output)
        
        return output
    

class Classifier(nn.Module):
    """This class implements the cosine similarity on the top of features.

    Arguments
    ---------
    device : str
        Device used, e.g., "cpu" or "cuda".
    lin_blocks : int
        Number of linear layers.
    lin_neurons : int
        Number of neurons in linear layers.
    out_neurons : int
        Number of classes.

    Example
    -------
    >>> classify = Classifier(input_size=2, lin_neurons=2, out_neurons=2)
    >>> outputs = torch.tensor([ [1., -1.], [-9., 1.], [0.9, 0.1], [0.1, 0.9] ])
    >>> outupts = outputs.unsqueeze(1)
    >>> cos = classify(outputs)
    >>> (cos < -1.0).long().sum()
    tensor(0)
    >>> (cos > 1.0).long().sum()
    tensor(0)
    """

    def __init__(self, d_in, d_out, device="cpu", num_blocks=0):
        super().__init__()
        self.blocks = nn.ModuleList()

        for block_index in range(num_blocks):
            self.blocks.extend([nn.BatchNorm1d(d_in), nn.Linear(d_in, d_in)])
            
        # Final Layer
        self.weight = nn.Parameter(torch.FloatTensor(d_out, d_in, device=device))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        """Returns the output probabilities over speakers.

        Arguments
        ---------
        x : torch.Tensor
            Torch tensor.
        """
        for layer in self.blocks:
            x = layer(x)

        # Need to be normalized
        x = F.linear(F.normalize(x.squeeze(1)), F.normalize(self.weight))
        return x
    
class Detector(nn.Module):
    device = "cpu"
    
    def __init__(self, d_in, d_hidden, n_classes, dropout=0.1, attention_channels=128, num_blocks=1):
        super().__init__()
        self.asp_layer = AttentiveStatisticsPooling(d_in, attention_channels=attention_channels)
        self.resnet = ResNet(d_in*2, d_hidden, dropout=dropout, num_blocks=num_blocks)
        self.classifier = Classifier(d_hidden, n_classes)
        
    def forward(self, x):
        output = self.classifier(self.resnet(self.asp_layer(x)))
        return output

# class DetectorV2(nn.Module):
    
#     def __init__(self, n_heads, n_layers, d_hidden, n_classes, dropout=0.1, num_blocks=1):
#         super().__init__()
#         self.n_heads = n_heads
#         self.n_layers = n_layers
#         self.asp_layer_headwise = AttentiveStatisticsPooling(n_heads, attention_channels=2*n_heads)
#         self.asp_layer_layerwise = AttentiveStatisticsPooling(n_layers, attention_channels=2*n_layers)
#         self.resnet = ResNet(n_layers*2, d_hidden, dropout=dropout, num_blocks=num_blocks)
#         self.classifier = Classifier(d_hidden, n_classes)
        
#     def forward(self, x):
#         B, nL, nH, nR, nP = x.size()
#         assert nL == self.n_layers and nH == self.n_heads
#         x = x.permute(0, 4, 1, 2, 3)
#         x = x.reshape((B*nP*nL, nH, nR))
#         x = self.asp_layer_headwise(x)
#         x = x.reshape((B*nP, nL, 2*nH))
#         x = self.asp_layer_layerwise(x)
#         output = self.classifier(self.resnet(x))
#         return output
    
class DetectorV2(nn.Module):
    device = "cpu"
    
    def __init__(self, n_heads, n_layers, d_hidden, n_classes, dropout=0.1, num_blocks=1):
        super().__init__()
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.asp_layer_headwise = AttentiveStatisticsPooling(n_heads, attention_channels=2*n_heads)
        self.resnet1 = ResNet(n_heads*2, n_heads*2, dropout=dropout, num_blocks=2)   # 0919
        self.asp_layer_layerwise = AttentiveStatisticsPooling(n_layers, attention_channels=2*n_layers)
        self.resnet2 = ResNet(n_layers*2, d_hidden, dropout=dropout, num_blocks=num_blocks)
        self.classifier = Classifier(d_hidden, n_classes)
        
    def forward(self, x):
        B, nL, nH, nR, nP = x.size()
        assert nL == self.n_layers and nH == self.n_heads
        x = x.permute(0, 4, 1, 2, 3)
        x = x.reshape((B*nP*nL, nH, nR))
        x = self.asp_layer_headwise(x)
        x = self.resnet1(x)
        x = x.reshape((B*nP, nL, 2*nH))
        x = self.asp_layer_layerwise(x)
        output = self.classifier(self.resnet2(x))
        return output
    def embedding(self, x):
        B, nL, nH, nR, nP = x.size()
        assert nL == self.n_layers and nH == self.n_heads
        x = x.permute(0, 4, 1, 2, 3)
        x = x.reshape((B*nP*nL, nH, nR))
        x = self.asp_layer_headwise(x)
        x = self.resnet1(x)
        x = x.reshape((B*nP, nL, 2*nH))
        x = self.asp_layer_layerwise(x)
        output = self.classifier(self.resnet2(x))
        return output, x
    
# class DetectorV3(nn.Module):
#     device = "cpu"
    
#     def __init__(self, n_heads, n_layers, d_hidden, n_classes, dropout=0.1, num_blocks=1):
#         super().__init__()
#         self.n_heads = n_heads
#         self.n_layers = n_layers
#         self.asp_layer_headwise = AttentiveStatisticsPooling(n_heads, attention_channels=2*n_heads)
#         self.resnet1 = ResNet(n_heads*2, n_layers, dropout=dropout, num_blocks=2)   # 0919
#         # self.asp_layer_layerwise = AttentiveStatisticsPooling(n_layers, attention_channels=2*n_layers)
#         self.resnet2 = ResNet(n_layers*n_layers, d_hidden, dropout=dropout, num_blocks=num_blocks)
#         self.classifier = Classifier(d_hidden, n_classes)
        
#     def forward(self, x):
#         B, nL, nH, nR, nP = x.size()
#         assert nL == self.n_layers and nH == self.n_heads
#         x = x.permute(0, 4, 1, 2, 3)
#         x = x.reshape((B*nP*nL, nH, nR))
#         x = self.asp_layer_headwise(x)
#         x = x.reshape((B*nP, nL, 2*nH))
#         x = self.resnet1(x)
#         x = x.reshape((B*nP, nL*nL))
#         # x = self.asp_layer_layerwise(x)
#         output = self.classifier(self.resnet2(x))
#         return output
        

def get_model(train_config, args=None, device="cpu", train=False):
    if train_config["version"][1] == "2":
        model = DetectorV2(n_heads=train_config["attn_data"]["n_heads"], 
                    n_layers=train_config["attn_data"]["n_layers"], 
                    d_hidden=train_config["model"]["d_hidden"], 
                    n_classes=train_config["model"]["n_classes"], 
                    dropout=train_config["model"]["dropout"], 
                    num_blocks=train_config["model"]["num_blocks"]).to(device)
    elif train_config["version"][1] == "1":
        model = Detector(d_in=train_config["attn_data"]["n_layers"]*train_config["attn_data"]["n_heads"], 
                        d_hidden=train_config["model"]["d_hidden"], 
                        n_classes=train_config["model"]["n_classes"], 
                        dropout=train_config["model"]["dropout"], 
                        attention_channels=train_config["attn_data"]["n_layers"]*train_config["attn_data"]["n_heads"]*2,    # train_config["model"]["attention_channels"], 
                        num_blocks=train_config["model"]["num_blocks"]).to(device)
    # elif train_config["version"][1] == "3":
    #     model = DetectorV2(n_heads=train_config["attn_data"]["n_heads"], 
    #                 n_layers=train_config["attn_data"]["n_layers"], 
    #                 d_hidden=train_config["model"]["d_hidden"], 
    #                 n_classes=train_config["model"]["n_classes"], 
    #                 dropout=train_config["model"]["dropout"], 
    #                 num_blocks=train_config["model"]["num_blocks"]).to(device)
    
    if args and args.restore_step:
        ckpt_path = os.path.join(
            train_config["path"]["ckpt_path"],
            "{}.pth.tar".format(args.restore_step),
        )
        ckpt = torch.load(ckpt_path)
        model.load_state_dict(ckpt["model"])

    if train:
        scheduled_optim = ScheduledOptim(
            model, train_config, args.restore_step
        )
        if args.restore_step:
            scheduled_optim.load_state_dict(ckpt["optimizer"])

        model.train()
        return model, scheduled_optim

    model.eval()
    model.requires_grad_ = False
    model.device = device
    return model


def get_param_num(model):
    num_param = sum(param.numel() for param in model.parameters())
    return num_param