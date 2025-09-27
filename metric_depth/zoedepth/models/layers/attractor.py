# MIT License

# Copyright (c) 2022 Intelligent Systems Lab Org

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# File author: Shariq Farooq Bhat

import torch
import torch.nn as nn


@torch.jit.script
def exp_attractor(dx, alpha: float = 300, gamma: int = 2):
    """Exponential attractor: dc = exp(-alpha*|dx|^gamma) * dx , where dx = a - c, a = attractor point, c = bin center, dc = shift in bin centermmary for exp_attractor

    Args:
        dx (torch.Tensor): The difference tensor dx = Ai - Cj, where Ai is the attractor point and Cj is the bin center.
        alpha (float, optional): Proportional Attractor strength. Determines the absolute strength. Lower alpha = greater attraction. Defaults to 300.
        gamma (int, optional): Exponential Attractor strength. Determines the "region of influence" and indirectly number of bin centers affected. Lower gamma = farther reach. Defaults to 2.

    Returns:
        torch.Tensor : Delta shifts - dc; New bin centers = Old bin centers + dc
    """
    return torch.exp(-alpha*(torch.abs(dx)**gamma)) * (dx)


@torch.jit.script
def inv_attractor(dx, alpha: float = 300, gamma: int = 2):
    """Inverse attractor: dc = dx / (1 + alpha*dx^gamma), where dx = a - c, a = attractor point, c = bin center, dc = shift in bin center
    This is the default one according to the accompanying paper. 

    Args:
        dx (torch.Tensor): The difference tensor dx = Ai - Cj, where Ai is the attractor point and Cj is the bin center.
        alpha (float, optional): Proportional Attractor strength. Determines the absolute strength. Lower alpha = greater attraction. Defaults to 300.
        gamma (int, optional): Exponential Attractor strength. Determines the "region of influence" and indirectly number of bin centers affected. Lower gamma = farther reach. Defaults to 2.

    Returns:
        torch.Tensor: Delta shifts - dc; New bin centers = Old bin centers + dc
    """
    return dx.div(1+alpha*dx.pow(gamma))


class AttractorLayer(nn.Module):
    def __init__(self, in_features, n_bins, n_attractors=16, mlp_dim=128, min_depth=1e-3, max_depth=10,
                 alpha=300, gamma=2, kind='sum', attractor_type='exp', memory_efficient=False):
        """
        Attractor layer for bin centers. Bin centers are bounded on the interval (min_depth, max_depth)
        """
        super().__init__()

        self.n_attractors = n_attractors
        self.n_bins = n_bins
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.alpha = alpha
        self.gamma = gamma
        self.kind = kind
        self.attractor_type = attractor_type
        self.memory_efficient = memory_efficient

        self._net = nn.Sequential(
            nn.Conv2d(in_features, mlp_dim, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(mlp_dim, n_attractors*2, 1, 1, 0),  # x2 for linear norm
            nn.ReLU(inplace=True)
        )

    def forward(self, x, b_prev, prev_b_embedding=None, interpolate=True, is_for_query=False):
        """
        Args:
            x (torch.Tensor) : feature block; shape - n, c, h, w
            b_prev (torch.Tensor) : previous bin centers normed; shape - n, prev_nbins, h, w
        
        Returns:
            tuple(torch.Tensor,torch.Tensor) : new bin centers normed and scaled; shape - n, nbins, h, w
        """
        if prev_b_embedding is not None:
            if interpolate:
                prev_b_embedding = nn.functional.interpolate(
                    prev_b_embedding, x.shape[-2:], mode='bilinear', align_corners=True)
            x = x + prev_b_embedding

        A = self._net(x)
        eps = 1e-3
        A = A + eps
        n, c, h, w = A.shape
        A = A.view(n, self.n_attractors, 2, h, w)
        A_normed = A / A.sum(dim=2, keepdim=True)  # n, a, 2, h, w
        A_normed = A[:, :, 0, ...]  # n, na, h, w

        b_prev = nn.functional.interpolate(
            b_prev, (h, w), mode='bilinear', align_corners=True)
        b_centers = b_prev

        if self.attractor_type == 'exp':
            dist = exp_attractor
        else:
            dist = inv_attractor

        if not self.memory_efficient:
            func = {'mean': torch.mean, 'sum': torch.sum}[self.kind]
            # .shape N, nbins, h, w
            delta_c = func(dist(A_normed.unsqueeze(
                2) - b_centers.unsqueeze(1)), dim=1)
        else:
            delta_c = torch.zeros_like(b_centers, device=b_centers.device)
            for i in range(self.n_attractors):
                # .shape N, nbins, h, w
                delta_c += dist(A_normed[:, i, ...].unsqueeze(1) - b_centers)

            if self.kind == 'mean':
                delta_c = delta_c / self.n_attractors

        b_new_centers = b_centers + delta_c
        B_centers = (self.max_depth - self.min_depth) * \
            b_new_centers + self.min_depth
        B_centers, _ = torch.sort(B_centers, dim=1)
        B_centers = torch.clip(B_centers, self.min_depth, self.max_depth)
        return b_new_centers, B_centers
        return 1,1


class AttractorLayerUnnormed(nn.Module):
    def __init__(self, in_features, n_bins, n_attractors=16, mlp_dim=128, min_depth=1e-3, max_depth=10,
                 alpha=300, gamma=2, kind='sum', attractor_type='exp', memory_efficient=False):
        """
        Attractor layer for bin centers. Bin centers are unbounded
        """
        super().__init__()

        self.n_attractors = n_attractors
        self.n_bins = n_bins
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.alpha = alpha
        self.gamma = gamma
        self.kind = kind
        self.attractor_type = attractor_type
        self.memory_efficient = memory_efficient



        # self.pre_net = nn.Sequential(
        #     nn.Conv2d(n_bins, 1024, 1, 1, 0),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(1024,in_features, 1, 1, 0),  # x2 for linear norm
        #     nn.Softplus()
        # )

        self._net = nn.Sequential(
            nn.Conv2d(in_features, mlp_dim, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(mlp_dim, n_attractors, 1, 1, 0),
            nn.Softplus()
        )
        # self._net = nn.Sequential(
        #     nn.Conv2d(in_features, 128, 1, 1, 0),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(128, 128, 1, 1, 0),
        #     nn.Softplus()
        # )
    def forward(self, x, b_prev, prev_b_embedding=None, interpolate=True, is_for_query=False):
        """
        Args:
            x (torch.Tensor) : feature block; shape - n, c, h, w
            b_prev (torch.Tensor) : previous bin centers normed; shape - n, prev_nbins, h, w
        
        Returns:
            tuple(torch.Tensor,torch.Tensor) : new bin centers unbounded; shape - n, nbins, h, w. Two outputs just to keep the API consistent with the normed version
        """
        if prev_b_embedding is not None:
            if interpolate:
                prev_b_embedding = nn.functional.interpolate(
                    prev_b_embedding, x.shape[-2:], mode='bilinear', align_corners=True)
            x = x + prev_b_embedding
        
        n, c, h, w = x.shape

        b_prev = nn.functional.interpolate(
            b_prev, (h, w), mode='bilinear', align_corners=True)
        b_centers = b_prev
    
        # b_prev_interp = self.pre_net(b_prev)  # shape n, c, h, w
        # x_aug = torch.cat([x, b_prev_interp], dim=1) 
        # A = self._net(x_aug)
        A = self._net(x)
        
        if self.attractor_type == 'exp':
            dist = exp_attractor
        else:
            dist = inv_attractor

        if not self.memory_efficient:
            func = {'mean': torch.mean, 'sum': torch.sum}[self.kind]
            # .shape N, nbins, h, w
            delta_c = func(
                dist(A.unsqueeze(2) - b_centers.unsqueeze(1)), dim=1)
        else:
            delta_c = torch.zeros_like(b_centers, device=b_centers.device)
            for i in range(self.n_attractors):
                delta_c += dist(A[:, i, ...].unsqueeze(1) -
                                b_centers)  # .shape N, nbins, h, w

            if self.kind == 'mean':
                delta_c = delta_c / self.n_attractors

        b_new_centers = b_centers + delta_c
        # b_new_centers = b_centers + A*self.max_depth

        B_centers = b_new_centers

        return b_new_centers, B_centers
    # def forward(self, x, b_prev, prev_b_embedding=None, prev_confidence=None, interpolate=True, is_for_query=False):
    #     """
    #     Args:
    #         x (torch.Tensor): 当前尺度特征图 (n, c, h, w)
    #         b_prev (torch.Tensor): 上一尺度预测的 bin centers (n, nbins, h_prev, w_prev)
    #         prev_b_embedding (torch.Tensor): 上一尺度的 embedding 特征 (n, c, h_prev, w_prev)
    #         prev_confidence (torch.Tensor): 上一尺度置信度 (n, nbins, h_prev, w_prev)
    #         interpolate (bool): 是否将上一尺度上采样对齐到当前尺寸

    #     Returns:
    #         Tuple[torch.Tensor, torch.Tensor]: 新 bin centers, 第二个值只是为了接口兼容
    #     """

    #     if prev_b_embedding is not None:
    #         if interpolate:
    #             prev_b_embedding = nn.functional.interpolate(
    #                 prev_b_embedding, size=x.shape[-2:], mode='bilinear', align_corners=True
    #             )
    #         x = x + prev_b_embedding

    #     n, c, h, w = x.shape

    #     # 上采样前一尺度的 bin centers 和置信度
        
    #     if prev_confidence is not None:

    #         b_centers = nn.functional.interpolate(
    #             b_prev, size=(h, w), mode='bilinear', align_corners=True
    #         )
    #         conf_prev = nn.functional.interpolate(
    #             prev_confidence, size=(h, w), mode='bilinear', align_corners=True
    #         )
    #     else:
    #         raise ValueError("prev_confidence must be provided for confidence-based alignment.")

    #     # 获取当前尺度的 bin center 和 confidence
    #     A = self._net(x)  # shape: (n, nbins*2, h, w)
    #     A = A.view(n, 2, self.n_bins, h, w)
    #     center = A[:, 0, ...]     # 当前尺度的 bin 值预测: (n, nbins, h, w)
    #     conf_cur = A[:, 1, ...]   # 当前尺度的置信度: (n, nbins, h, w)

    #     # 决定每个 bin 的 base：置信度大的为 base
    #     use_cur = conf_cur >= conf_prev               # shape: (n, nbins, h, w)
    #     base_bin = torch.where(use_cur, center, b_centers)  # 选置信度更高的 bin 作为基准
    #     shift_weight = torch.where(use_cur, conf_prev, conf_cur)  # 取较小置信度作为 shift 权重

    #     # 计算 shift（delta_c）
    #     if self.attractor_type == 'exp':
    #         dist = exp_attractor
    #     else:
    #         dist = inv_attractor

    #     if not self.memory_efficient:
    #         func = {'mean': torch.mean, 'sum': torch.sum}[self.kind]
    #         delta_shift = func(
    #             dist(center.unsqueeze(2) - b_centers.unsqueeze(1)), dim=1  # (n, nbins, h, w)
    #         )
    #     else:
    #         delta_shift = torch.zeros_like(b_centers)
    #         for i in range(self.n_attractors):
    #             delta_shift += dist(center[:, i, ...].unsqueeze(1) - b_centers)
    #         if self.kind == 'mean':
    #             delta_shift = delta_shift / self.n_attractors

    #     # 应用 shift 权重
    #     delta_c = delta_shift * shift_weight  # shift 强度受低置信度约束
    #     b_new_centers = base_bin + delta_c



    #     final_confidence = torch.max(conf_cur, conf_prev)

    #     return b_new_centers,b_new_centers, final_confidence
    #         # return b_new_centers, b_new_centers  # 第二个返回值为接口兼容保留

