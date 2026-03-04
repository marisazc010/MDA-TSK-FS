import torch
import torch.nn as nn
import torch.nn.functional as F

# class AntecedentDeformableAttentionGMF(nn.Module):
#     def __init__(self, in_dim, n_rule, init_sigma=1.0, eps=1e-8, hidden_dim=256):
#         super().__init__()
#         self.in_dim = in_dim
#         self.n_rule = n_rule
#         self.eps = eps
#         self.hidden_dim = hidden_dim
#
#         # 可训练参数：中心、形变偏移、标准差
#         self.center = nn.Parameter(torch.randn(in_dim, n_rule))        # μ
#         self.offset = nn.Parameter(torch.zeros(in_dim, n_rule))        # Δμ
#         self.sigma = nn.Parameter(torch.ones(in_dim, n_rule) * init_sigma)  # σ
#
#         # 注意力机制，先降维再映射到规则数
#         self.attn_layer = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#             nn.Tanh(),
#             nn.Linear(hidden_dim, n_rule)
#         )
#
#     def forward(self, X):
#         # X: [batch_size, in_dim]
#         batch_size = X.size(0)
#
#         # 扩展X维度匹配形变高斯参数: [B, D, R]
#         X_expanded = X.unsqueeze(2).expand(-1, self.in_dim, self.n_rule)  # [B, D, R]
#
#         # 计算变形后的高斯中心
#         deform_center = self.center + self.offset  # [D, R]
#
#         # 计算高斯函数值
#         gauss = -0.5 * ((X_expanded - deform_center)**2) / (self.sigma**2 + self.eps)  # [B, D, R]
#
#         # 沿特征维度求和得到规则激活强度
#         firing = gauss.sum(dim=1)  # [B, R]
#
#         # 计算注意力权重
#         attn_scores = self.attn_layer(X)  # [B, R]
#         attn_weights = F.softmax(attn_scores, dim=1)  # [B, R]
#
#         # 融合激活强度和注意力权重
#         combined = firing * attn_weights
#
#         # 最终规则激活，归一化
#         frs = F.softmax(combined, dim=1)  # [B, R]
#
#         # frs = F.softmax(firing, dim=1)  # [B, R]
#         return frs
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
def get_valid_num_heads(embed_dim, max_heads=8):
    for h in reversed(range(1, max_heads + 1)):
        if embed_dim % h == 0:
            return h
    return 1  # fallback

# class AntecedentDeformableAttentionGMF(nn.Module):
#     def __init__(self, in_dim, n_rule, init_sigma=1.0, eps=1e-8, attn_heads=4):
#         super().__init__()
#         self.in_dim = in_dim
#         self.n_rule = n_rule
#         self.eps = eps
#
#         # 可训练参数：中心、形变偏移、标准差
#         self.center = nn.Parameter(torch.randn(in_dim, n_rule))        # μ
#         self.offset = nn.Parameter(torch.zeros(in_dim, n_rule))        # Δμ
#         self.sigma = nn.Parameter(torch.ones(in_dim, n_rule) * init_sigma)  # σ
#
#         # Self-Attention 层
#         attn_heads = get_valid_num_heads(in_dim)  # 添加这行
#         self.attn = nn.MultiheadAttention(embed_dim=in_dim, num_heads=attn_heads, batch_first=True)
#
#         self.attn_fc = nn.Linear(in_dim, n_rule)
#
#     def forward(self, X):
#         # X: [B, D]
#         B = X.size(0)
#
#         # ========== 1. 高斯规则激活（带形变） ==========
#         X_expanded = X.unsqueeze(2).expand(-1, self.in_dim, self.n_rule)  # [B, D, R]
#         deform_center = self.center + self.offset  # [D, R]
#         gauss = -0.5 * ((X_expanded - deform_center)**2) / (self.sigma**2 + self.eps)  # [B, D, R]
#         firing = gauss.sum(dim=1)  # [B, R]
#
#         # ========== 2. Self-Attention 注意力调控 ==========
#         X_seq = X.unsqueeze(1)  # [B, 1, D] - 伪造一个“序列长度”为1的输入
#         attn_out, _ = self.attn(X_seq, X_seq, X_seq)  # [B, 1, D]
#         attn_scores = self.attn_fc(attn_out.squeeze(1))  # [B, R]
#         attn_weights = F.softmax(attn_scores, dim=-1)  # [B, R]
#
#         # ========== 3. 加权融合 ==========
#         combined = firing * attn_weights  # [B, R]
#         frs = F.softmax(combined, dim=1)  # [B, R]
#
#         return frs
class AntecedentDeformableAttentionGMF(nn.Module):
    def __init__(self, in_dim, n_rule, init_sigma=1.0, eps=1e-8, attn_heads=4,
                 use_offset=True, use_attention=True):
        super().__init__()
        self.in_dim = in_dim
        self.n_rule = n_rule
        self.eps = eps
        self.use_offset = use_offset
        self.use_attention = use_attention

        # 高斯前件参数
        self.center = nn.Parameter(torch.randn(in_dim, n_rule))
        self.offset = nn.Parameter(torch.zeros(in_dim, n_rule))
        self.sigma = nn.Parameter(torch.ones(in_dim, n_rule) * init_sigma)

        if self.use_attention:
            attn_heads = get_valid_num_heads(in_dim)
            self.attn = nn.MultiheadAttention(embed_dim=in_dim, num_heads=attn_heads, batch_first=True)
            self.attn_fc = nn.Linear(in_dim, n_rule)

    def forward(self, X, return_attn=False):
        device = next(self.parameters()).device
        X = X.to(device)

        B = X.size(0)

        # ========== 1. 可形变高斯规则激活 ==========
        deform_center = self.center + self.offset if self.use_offset else self.center
        X_expanded = X.unsqueeze(2).expand(-1, self.in_dim, self.n_rule)
        gauss = -0.5 * ((X_expanded - deform_center)**2) / (self.sigma**2 + self.eps)
        firing = gauss.sum(dim=1)  # [B, R]

        # ========== 2. Self-Attention 规则调控 ==========
        if self.use_attention:
            X_seq = X.unsqueeze(1)
            attn_out, _ = self.attn(X_seq, X_seq, X_seq)

            attn_scores = self.attn_fc(attn_out.squeeze(1))
            attn_weights = F.softmax(attn_scores, dim=-1)



        else:
            attn_weights = torch.ones_like(firing)  # 全为1，相当于不加注意力

        # ========== 3. 加权融合 ==========
        combined = firing * attn_weights
        frs = F.softmax(combined, dim=1)

        if return_attn:
            return frs, attn_weights

        return frs
    # def forward(self, X, return_attn=False):
    #     device = next(self.parameters()).device
    #     X = X.to(device)
    #
    #     B = X.size(0)
    #
    #     # ========== 1. 可形变高斯规则激活（广播方式） ==========
    #     deform_center = self.center + self.offset if self.use_offset else self.center
    #     # X: [B, in_dim], deform_center: [in_dim, n_rule] -> 自动广播到 [B, in_dim, n_rule]
    #     gauss = -0.5 * ((X.unsqueeze(-1) - deform_center) ** 2) / (self.sigma**2 + self.eps)
    #     firing = gauss.sum(dim=1)  # [B, n_rule]
    #
    #     # ========== 2. Self-Attention 规则调控 ==========
    #     if self.use_attention:
    #         X_seq = X.unsqueeze(1)  # [B, 1, in_dim]
    #         attn_out, _ = self.attn(X_seq, X_seq, X_seq)
    #         attn_scores = self.attn_fc(attn_out.squeeze(1))  # [B, n_rule]
    #         attn_weights = F.softmax(attn_scores, dim=-1)
    #     else:
    #         attn_weights = torch.ones_like(firing)
    #
    #     # ========== 3. 加权融合 ==========
    #     combined = firing * attn_weights
    #     frs = F.softmax(combined, dim=1)
    #
    #     if return_attn:
    #         return frs, attn_weights
    #
    #     return frs
