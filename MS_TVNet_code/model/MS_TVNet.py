import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math
from torch.nn.modules.utils import _triple



class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        
        """
        d_model: means output dim
        x=torch.randn(32,96,1)
        model=PositionalEmbedding(256)
        y=model(x)==>(1,96,d_model=256)
        """
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        
        """
        c_in: means input dim
        d_model: means output dim
        model=TokenEmbedding(8,256)
        x=torch.randn(32,96,8)
        y==>(32,96,256)
        """
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x
    
class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        """
        c_in: means input dim
        d_model: means output dim
        model=DataEmbedding(8,256)(x)
        x=torch.randn(32,96,8)
        y==>(32,96,256)
        """
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x):
        
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)

def FFT_for_Period(x, k=2):
    # x: [B, T, C]
    #print(x.shape)
    xf = torch.fft.rfft(x, dim=1)               # [B, F, C]
    #print(xf.shape)
    xf_amp = (xf.real ** 2 + xf.imag ** 2).sqrt()                   # 取模，仍为 [B, F, C]
    # Step 1: 平均 batch 和通道维度
    frequency_list = xf_amp.mean(dim=0).mean(dim=-1)  # [F]

    # Step 2: 排除直流分量
    frequency_list[0] = 0

    # Step 3: 选出最大幅值频率对应的周期
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()       # [k]

    # Step 4: 对应周期
    period = x.shape[1] // top_list                  # [k]

    # Step 5: 返回每个 batch 在 top-k 周期上的频域特征
    xf_amp_mean = xf_amp.mean(dim=-1)                # [B, F]
    selected_freq_feature = xf_amp_mean[:, top_list] # [B, k]

    return period, selected_freq_feature


class FFT_PatchExtractor:
    def __init__(self, top_k=3):
        self.top_k = top_k

    def get_patch_length(self, x):
        """
        x: (B, L, C)
        Return: int, estimated dominant period
        """
        # FFT over time axis
        # x_fft = torch.fft.rfft(x, dim=1)  # (B, L//2+1, C)
        # amplitude = torch.mean(torch.abs(x_fft), dim=0).mean(-1)  # (L//2+1,)

        # topk = torch.topk(amplitude, k=self.top_k, largest=True)
        # freqs = topk.indices + 1  # skip the DC component
        # periods = x.size(1) // freqs  # estimated periods
        # patch_len = max(int(torch.median(periods.float()).item()), 1)
        patch_len,selected_freq_feature=FFT_for_Period(x)
        return patch_len,selected_freq_feature
    

# class FFTAdaptiveEmbedding(nn.Module):
#     def __init__(self, stride=12):
#         super(FFTAdaptiveEmbedding, self).__init__()
#         self.stride = stride
#         self.extractor = FFT_PatchExtractor()

#     def forward(self, x):
#         # x: (B, L, C)
#         patch_len = self.extractor.get_patch_length(x).item()
#         conv = nn.Conv1d(1, patch_len, kernel_size=patch_len, stride=self.stride, padding=0)
#         B, L, M = x.shape
#         x = x.reshape(B * M, L, 1).permute(0, 2, 1)  # (B*M,1,L)
#         x_pad = F.pad(x, pad=(0, patch_len - self.stride), mode='replicate')
#         x_emb = conv(x_pad).permute(0, 2, 1).unsqueeze(-1)
#         x_emb = x_emb.reshape(B, x_emb.shape[1], -1, M)
#         odd = x_emb[:, :, 0::2, :]
#         even = x_emb[:, :, 1::2, :]
#         x_emb = torch.stack([odd, even], dim=2)  # (B, N, 2, P/2, M)
#         return x_emb

 
class FFTAdaptiveEmbedding(nn.Module):
    def __init__(self, stride=12, top_k=3):
        super(FFTAdaptiveEmbedding, self).__init__()
        self.stride = stride
        self.extractor = FFT_PatchExtractor(top_k=top_k)
        self.top_k = top_k
        self.convs = nn.ModuleList()  # 初始化空列表，稍后在 forward 中动态创建卷积

    def forward(self, x):
        # x: (B, L, C)
        patch_lengths,period_weight = self.extractor.get_patch_length(x)  # List[int], len = top_k

        B, L, M = x.shape
        x = x.reshape(B * M, L, 1).permute(0, 2, 1)  # (B*M, 1, L)

        all_embs = []
        for patch_len in patch_lengths:
            conv = nn.Conv1d(1, patch_len, kernel_size=patch_len, stride=self.stride, padding=0).to(x.device)
            x_pad = F.pad(x, pad=(0, patch_len - self.stride), mode='replicate')  # pad to match kernel
            x_emb = conv(x_pad)  # (B*M, patch_len, N)
            x_emb = x_emb.permute(0, 2, 1).unsqueeze(-1)  # (B*M, N, patch_len, 1)
            x_emb = x_emb.reshape(B, x_emb.shape[1], -1, M)  # (B, N, patch_len, M)

            # Split into odd-even sequence pairs
            odd = x_emb[:, :, 0::2, :]
            even = x_emb[:, :, 1::2, :]
            pairwise_emb = torch.stack([odd, even], dim=2)  # (B, N, 2, P/2, M)
            all_embs.append(pairwise_emb)

        return all_embs,period_weight  # List of (B, N, 2, P/2, M), length = top_k

class TimesBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, num_period=4):
    #def __init__(self,configs,stride=1, padding=0, dilation=1, groups=1, bias=True, num_period=4):
        super(TimesBlock, self).__init__()
        
        kernel_size = kernel_size #(1,3,3)
        stride = _triple(stride)
        padding = _triple(padding)
        dilation = _triple(dilation)

        
        assert stride[0] == 1
        assert padding[0] == 0
        assert dilation[0] == 1

#         self.in_channels = configs.d_model
#         self.out_channels = configs.d_model
#         self.kernel_size = configs.kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.num_period = num_period

        # Dynamic weights
        self.Wi = nn.Parameter(torch.Tensor(1, out_channels, in_channels, kernel_size[1], kernel_size[2]))
        nn.init.kaiming_uniform_(self.Wi, a=math.sqrt(5))

        # Inter Period modelling
        self.inter_period_pool = nn.AdaptiveAvgPool3d((None, 1, 1)) # C x T x 1 x 1 T= num_period
        self.period_conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.bn_relu = nn.Sequential(
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.intra_period_pool = nn.AdaptiveAvgPool1d(1)
        # 1D conv to generate alpha
        self.alpha_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.Wi)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        b, c, t, h, w = x.size()  #(B,C,T,2,12)  odd_even split
        res = x
        # Inter period modelling
        peri_pool = self.inter_period_pool(x).view(b, c, t) #(B,C,T,2,12)==>(B,C,T)
        peri_pool = self.period_conv(peri_pool)#(B,C,T)
        peri_pool = self.bn_relu(peri_pool)#(B,C,T)
        
       
        # Combine spatial and temporal pools
        pooled = peri_pool #(B,C,T)
        pooled = self.intra_period_pool(pooled) #(B,C,T)==>(B,C,1)
        
        # Generate alpha
        alpha = self.alpha_conv(pooled).view(b, self.out_channels, 1, 1, 1)+1
        # Generate dynamic weights
        W_dynamic = self.Wi * alpha
        
        
        
        # Reshape x for 2D convolution
        x = x.view(b, c, t,h*w) #(B,C,T,2*L/2)
        # Perform convolution
        W_dynamic = W_dynamic.view(b * self.out_channels, c, self.kernel_size[1], self.kernel_size[2])
        output = F.conv2d(x, weight=W_dynamic, stride=self.stride[1:], padding=self.padding[1:], dilation=self.dilation[1:], groups=self.groups)
        output = F.conv_transpose2d(output, weight=W_dynamic, stride=self.stride[1:], padding=self.padding[1:], dilation=self.dilation[1:], groups=self.groups)
        output = output.view(b, self.out_channels, t, h, w)
        
        output = output+res
        
        return output
    
class SoftmaxWeightedFusion(nn.Module):
    def __init__(self, channels):
        super(SoftmaxWeightedFusion, self).__init__()
        self.proj = nn.Linear(channels, channels)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, x):
        """
        x: (B, C, T, 2, M)  -> merge across dim=3 (odd/even)
        """
        weights = self.proj(x.permute(0, 4, 2, 3, 1))  # (B, M, T, 2, C)
        weights = self.softmax(weights)
        x = x.permute(0, 4, 2, 3, 1)
        fused = torch.sum(weights * x, dim=3).permute(0, 4, 2, 1)  # (B,C,T,M)
        return fused

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.task_name = configs.task_name
        #self.extractor = FFT_PatchExtractor(top_k=3)
        self.enc_embedding = DataEmbedding(configs.c_in, configs.d_model)
        self.adaptive_reshape = FFTAdaptiveEmbedding(stride=configs.stride)
        self.block = TimesBlock(configs.d_model, configs.d_model, (1, 3, 3))
        self.blocks = nn.ModuleList([TimesBlock(configs.d_model, configs.d_model, (1, 3, 3)) for _ in range(3)])

        self.fusion = SoftmaxWeightedFusion(configs.d_model)
        self.fc1 = nn.Linear(configs.seq_len, configs.pred_len)
        self.fc2 = nn.Linear(configs.d_model, configs.c_out)

    def forecast(self, x):
        x = self.enc_embedding(x)  # (B, L, D)
        #print(x.shape)
        B, _, C = x.shape
        embs,period_weight = self.adaptive_reshape(x)  # (B, N, 2, P/2, D)
        outs=[]
        scores = []
        for i, emb in enumerate(embs):
            emb = emb.permute(0, 4, 1, 2, 3)  # (B, D, N, 2, P/2)
            out = self.blocks[i](emb)  
            out = out.contiguous().view(B,-1,C)
            #print(out.shape)
            outs.append(out)

            score = out.mean(dim=(1, 2))  # (B,)
            scores.append(score)
        
        scores = torch.stack(scores, dim=1)  # (B, top_k)
        weights = torch.softmax(scores, dim=1)  # (B, top_k)

        # Step 6: weighted fusion
        fused_list = []
        for i, out in enumerate(outs):
            w = weights[:, i].view(-1, 1, 1)  # (B, 1, 1)
            out = out[:, :96, :] 
            fused_list.append(out * w)

        fused = torch.stack(fused_list, dim=0).sum(dim=0)
        res=fused+x

        #fused = torch.cat(fused_list, dim=1)
        res = self.fc1(res.permute(0, 2, 1))  # (B, D, pred_len)
        res = self.fc2(res.permute(0, 2, 1))  # (B, pred_len, c_out)
        return res

    def forward(self, x):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x)
