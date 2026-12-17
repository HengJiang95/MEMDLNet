# -*- coding: utf-8 -*-
"""
Created on Fri Sep 27 10:37:58 2024

@author: Jiang Heng emil: h.jiang3@siat.ac.cn
"""
import torch.nn as nn
import torch
import torch.nn.functional as F
from einops import rearrange
import numbers
#from torch.nn.parameter import Parameter
from timm.models.layers import trunc_normal_
#import warnings
#from torch import einsum
from . import config
from .config import A, AT
###############################
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class PreNorm(nn.Module):
    def __init__(self, dim, fn,LayerNorm_type):
        super().__init__()
        self.fn = fn
        self.norm = LayerNorm(dim,LayerNorm_type)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)

        return self.fn(x, *args, **kwargs)

##########################################################################
##---------- Scale feature fusion block-----------------------
class Scale_Fusion_Block(nn.Module):
    def __init__(self, in_channels):
        super(Scale_Fusion_Block, self).__init__()
        #bias = False
        self.feat_fusion = nn.Conv2d(in_channels * 2, in_channels, 3, stride=1, padding=1)
        self.feat_expand = nn.Conv2d(in_channels, in_channels * 2, 3, stride=1, padding=1)
        self.diff_fusion = nn.Conv2d(in_channels * 2, in_channels, 3, stride=1, padding=1)
        self.encoder1 = nn.Conv2d(in_channels * 2, in_channels * 2, 1)

    def forward(self, x, y):
        feat = self.encoder1(torch.cat([x, y], dim=1))
        fused_feat = self.feat_fusion(feat)
        exp_feat = self.feat_expand(fused_feat)
        residual = exp_feat - feat
        residual = self.diff_fusion(residual)
        fused_feat = fused_feat + residual
        return fused_feat

    
################################################################################
        
    
#####################################################################################

##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
    
class MSFN(nn.Module):
    def __init__(
            self,
            dim,
    ):
        super(MSFN, self).__init__()
        self.dim = dim
        self.dim_sp = dim // 2
        self.conv_init = nn.Sequential(  # PW->DW->
            nn.Conv2d(dim, dim*2, 1),
        )

        self.conv1_1 = nn.Sequential(
            nn.Conv2d(self.dim_sp, self.dim_sp, kernel_size=3, padding=1,
                      groups=self.dim_sp),
        )
        self.conv1_2 = nn.Sequential(
            nn.Conv2d(self.dim_sp, self.dim_sp, kernel_size=5, padding=2,
                      groups=self.dim_sp),
        )
        self.conv1_3 = nn.Sequential(
            nn.Conv2d(self.dim_sp, self.dim_sp, kernel_size=7, padding=3,
                      groups=self.dim_sp),
        )

        self.gelu = nn.GELU()
        self.conv_fina = nn.Sequential(
            nn.Conv2d(dim*2, dim, 1),
        )


    def forward(self, x):
        x = self.conv_init(x)
        x = list(torch.split(x, self.dim_sp, dim=1))
        x[1] = self.conv1_1(x[1])
        x[2] = self.conv1_2(x[2])
        x[3] = self.conv1_3(x[3])
        x = torch.cat(x, dim=1)
        x = self.gelu(x)
        x = self.conv_fina(x)


        return x

##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        #self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        #self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.vfusion = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x, px):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)
        
        kv = self.qkv_dwconv(self.qkv(px))
        pk,pv = kv.chunk(2,dim=1)
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        
        pk = rearrange(pk, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        pv = rearrange(pv, 'b (head c) h w -> b head c (h w)', head=self.num_heads)


        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        pk = torch.nn.functional.normalize(pk, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        attn2 = (q @ pk.transpose(-2, -1)) * self.temperature
        attn2 = attn2.softmax(dim=-1)

        out = (attn @ v)
        out2 = (attn2 @ pv)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out2 = rearrange(out2, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        finalout = self.vfusion(torch.cat([out,out2],dim=1))
        out = self.project_out(finalout)
        return out

class TransformerBlock(nn.Module):
    def __init__(self,dim,num_heads,ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', num_blocks=2,):
        super(TransformerBlock,self).__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PreNorm(dim, Attention(dim,num_heads, bias),LayerNorm_type),
                #PreNorm(dim, FeedForward(dim, ffn_expansion_factor, bias),LayerNorm_type)
                PreNorm(dim, MSFN(dim),LayerNorm_type)
            ]))
       
    def forward(self, x,px):
        """
        x: [b,c,h,w]
        return out: [b,c,h,w]
        """ 
        for (attn, ffn) in self.blocks:
            #x = self.drop_path(attn(x,px)) + x
            #x = self.drop_path(ffn(x)) + x
            x = attn(x,px) + x
            x = ffn(x) + x
        return x


##########################################################################
##---------- Cross-Stage FFT attention transformer -----------------------

class CSFAFormer(nn.Module):
    def __init__(self, in_dim=1, out_dim=1, dim=32,num_blocks=[1, 1, 2],ffn_expansion_factor=3,gag_kernel=3,bias=False,):
        super(CSFAFormer, self).__init__()
        self.dim = dim
        
        dim_scale = dim
        # Input projection
       
        self.embedding = Inception(in_dim=in_dim,dim=dim_scale)
        #self.embedding = nn.Conv2d(in_dim, dim_scale, 3, 1, 1, bias=False)
        self.CS_FAB = TransformerBlock(dim=dim_scale, num_heads=2,num_blocks=1, ffn_expansion_factor=ffn_expansion_factor, bias=bias,  LayerNorm_type='WithBias')
        
        self.CS_FAB2 = TransformerBlock(dim=dim_scale, num_heads=4,num_blocks=1, ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type='WithBias')
        
        self.CS_FAB4 = TransformerBlock(dim=dim_scale, num_heads=8, num_blocks=2, ffn_expansion_factor=ffn_expansion_factor, bias=bias,  LayerNorm_type='WithBias')
        
        
        self.convnet = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1))
        #self.ELA = ELA(channel=dim_scale)
        #self.NAM = NAM(channels=dim_scale)
        
        #self.fusion = nn.Conv2d(dim_scale*2,dim_scale,kernel_size=1,bias=False)
        #self.fusion2 = nn.Conv2d(dim_scale*2,dim_scale,kernel_size=1,bias=False)
        self.fusion = Scale_Fusion_Block(in_channels=dim_scale)
        self.fusion2 = Scale_Fusion_Block(in_channels=dim_scale)
        #self.fusion = GroupedAttentionGate(F_g=dim_scale,F_l=dim_scale,F_int=dim_scale//2, kernel_size=gag_kernel, groups=dim_scale//2)
        #self.fusion2 = GroupedAttentionGate(F_g=dim_scale,F_l=dim_scale,F_int=dim_scale//2, kernel_size=gag_kernel, groups=dim_scale//2)
        
        self.down1 = nn.Conv2d(dim_scale, dim_scale, 4, 2, 1, bias=False)
        self.down2 = nn.Conv2d(dim_scale, dim_scale, 4, 2, 1, bias=False)
        self.down3 = nn.Conv2d(dim_scale, dim_scale, 4, 2, 1, bias=False)
        self.down4 = nn.Conv2d(dim_scale, dim_scale, 4, 2, 1, bias=False)
        
        self.up1 = nn.ConvTranspose2d(dim_scale, dim_scale, stride=2, kernel_size=2, padding=0, output_padding=0)
        self.up2 = nn.ConvTranspose2d(dim_scale, dim_scale, stride=2, kernel_size=2, padding=0, output_padding=0)
        # in phase multi-head self-attention IP-MSA

        # Output projection
        self.mapping = nn.Conv2d(dim_scale, out_dim, 3, 1, 1, bias=False)
        
        #### activation function
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x,px):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """
        '''
        b, c, h_inp, w_inp = x.shape
        hb, wb = 24, 24
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')
        px = F.pad(px, [0, pad_w, 0, pad_h], mode='reflect')
        '''
        # Embedding
        fea = self.embedding(x)
        #fea = self.NAM(fea)
        pfea = self.embedding(px)
        #pfea = self.NAM(pfea)
                
        fea2 = self.down1(fea)
        #fea2 = self.NAM(fea2)
        fea4 = self.down2(fea2)
        pfea2 = self.down3(pfea)
        #pfea2 = self.NAM(pfea2)
        pfea4 = self.down4(pfea2)
        
        fea4 = self.CS_FAB4(fea4,pfea4) # C=32
        #fea4 = self.convnet(fea4+pfea4)
        
        fea4 = self.up1(fea4)
        #fea4 = F.relu(F.interpolate(fea4,scale_factor=(2,2),mode ='bilinear')) 
        fea2 = torch.add(self.fusion2(fea2,fea4),fea4)
        #fea2 = self.fusion2(torch.cat([fea2,fea4],dim=1)) + fea4
        
        #fea2 = self.fusion2(torch.cat([fea2,fea4],dim=1))
        
        fea2 = self.CS_FAB2(fea2,pfea2) #C=16
        #fea2 = self.convnet(fea2+pfea2)
        
        fea2 = self.up2(fea2)
        #fea2 = F.relu(F.interpolate(fea2,scale_factor=(2,2),mode ='bilinear')) 

        fea = torch.add(self.fusion(fea,fea2),fea2) 
        #fea = self.fusion(torch.cat([fea,fea2],dim=1)) + fea2
        out = self.CS_FAB(fea,pfea) # C=8
        #out = self.convnet(fea+pfea)

        # Mapping
        out = self.mapping(out) + x
        return out#[:, :, :h_inp, :w_inp]
    
#################################################################################轻量化局部注意力


class Channel_Att(nn.Module):
    def __init__(self, channels, t=16):
        super(Channel_Att, self).__init__()
        self.channels = channels
        self.bn2 = nn.BatchNorm2d(self.channels, affine=True)
    def forward(self, x):
        residual = x
        x = self.bn2(x)
        weight_bn = self.bn2.weight.data.abs() / torch.sum(self.bn2.weight.data.abs())
        x = x.permute(0, 2, 3, 1).contiguous()
        x = torch.mul(weight_bn, x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = torch.sigmoid(x) * residual
        return x
        
class Spatial_Att(nn.Module):
    def __init__(self, kernel_size=7):
        super(Spatial_Att, self).__init__()
        self.kernel_size = kernel_size
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        # 输入特征：x，形状为 (B, C, H, W)
        residual = x
        # 计算每个像素的权重 (Pixel Normalization)
        pixel_weight = x.mean(dim=1, keepdim=True)  # 按通道求均值，形状为 (B, 1, H, W)
        normalized_weight = pixel_weight / pixel_weight.sum(dim=(2, 3), keepdim=True)  # 像素归一化
        # 加权输入特征
        x = x * normalized_weight  # 按像素位置加权
        x = torch.sigmoid(x) * residual  # 与原输入相乘
        return x
        
class NAM(nn.Module):
    def __init__(self, channels=32):
        super(NAM, self).__init__()
        self.Channel_Att = Channel_Att(channels)
        self.Spatial_Att = Spatial_Att()
    def forward(self, x):
        x_out1 = self.Channel_Att(x)
        x_out2 = self.Spatial_Att(x_out1)
        return x_out2



#################################################################################################
## --------- Momentum Enhanced Module （MEM）--------

class MEM(nn.Module):
    
    def __init__(self,n_feats,kernel_size=3,bias=True, bn=False, act=nn.ReLU(),conv=nn.Conv2d,reduction=4):

        super(MEM, self).__init__()
        
        dim_feats =32
        
        self.head = nn.Sequential(conv(n_feats, dim_feats, kernel_size, bias=bias,padding = kernel_size//2),
                                  act,
                                  conv(dim_feats, dim_feats, kernel_size, bias=bias,padding = kernel_size//2))
        self.tialed = conv(dim_feats, n_feats, kernel_size, bias=bias,padding = kernel_size//2)
      
        self.NAM = NAM()
    def forward(self, x):
        
        x = self.head(x)
        CA = self.NAM(x)
        CA = self.tialed(CA)
        
        return CA    

###################################################################################
class Inception(nn.Module):
    def __init__(self,in_dim,dim):
        super(Inception, self).__init__()
        self.convh = nn.Conv2d(in_dim, dim, 3, 1, 1, bias=False)
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, padding=0),
            nn.ReLU(inplace=True)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

        )
        self.branch3 = nn.Sequential(

            nn.Conv2d(dim, dim, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )

        self.convd = nn.Conv2d(dim*3, dim, 3, 1, 1, bias=False)
    def forward(self, x):
        x = self.convh(x)
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)

        outputs = [branch1, branch2, branch3]
        out = torch.cat(outputs, dim=1)
        return self.convd(out)    

##################################################################################

#################################################################################################
## -----------------Memory Enhanced Generalized Deep (Range-Null Decomposition) Unrolling Network --------------------------
class MEMDLNet(nn.Module):

    def __init__(self,num_iterations = 19):
        super(MEMDLNet, self).__init__()
        self.denoisers = nn.ModuleList([])
        self.MEMs = nn.ModuleList([])      
        self.rho = torch.nn.Parameter(torch.tensor(0.5),requires_grad=True)
        #self.rho1 = torch.nn.Parameter(torch.tensor(0.5),requires_grad=True)
        self.softmax = nn.Softmax(dim=-1)
        self.t = torch.nn.Parameter(torch.tensor(0.001),requires_grad=True)
        torch.nn.init.normal_(self.rho, mean=0.1, std=0.01)
        
        #self.A = ResBlock(default_conv,1,3)
        #self.AT = ResBlock(default_conv,1,3)
        
        for _ in range(num_iterations):
            self.denoisers.append(
                CSFAFormer(in_dim=1, out_dim=1, dim=32),
            )
            self.MEMs.append(
            MEM(1),
            )   
            
        self.num_iterations = num_iterations
    
    def forward(self, y):
        
        # initial x0 FBP
        #y = pbeam.filter_sinogram(y)#hamming ramp
        #x = pbeam.backprojection(y)
        [b,c,h,w] = y.size()
        x = y.new_zeros((b, c, config.image_size, config.image_size))
        sp = x # start point # v
        #z  = x
        p_last = x # output of last phase
        
        for i in range(self.num_iterations):
            
            # DNN
            ## FGDM
            #phixsy_1 = self.A(sp) - sp
            #sp = sp - self.rho*self.AT(phixsy_1)
            ## RND
            #phixsy_1 = sp - self.A(sp)  
            #sp = sp + self.rho*self.AT(phixsy_1)
            
            # 数值计算
            ##GDM
            lam_step = torch.div(self.rho, self.rho* self.softmax(sp)  + 1)
            temp = A(sp)-y
            temp = AT(temp)*self.t
            sp   = sp - lam_step* temp
            ## RND 
            #temp = y - A(sp)
            #temp = AT(temp)*self.t
            #sp   = sp + self.rho* temp
            
            if i == 0:
                cross_phase = sp
            else:
                cross_phase = cross_phase_save
                
            cross_phase_save = sp
            p_cur = self.denoisers[i](sp,cross_phase)  # x
            
            
            if i<self.num_iterations-1:
                # update start point
                #sp = p_cur + self.MEMs[i](p_cur - p_last)
                sp = p_cur + (p_cur - p_last) # ablation MEM
                # update output of last phase
                p_last = p_cur
                
        return p_cur
