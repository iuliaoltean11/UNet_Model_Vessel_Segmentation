import torch
import torch.nn as nn

class DynamicTverskyLoss(nn.Module):
    def __init__(self, alpha_base=0.3, beta_base=0.7, smooth=1):
        super(DynamicTverskyLoss, self).__init__()
        self.alpha_base = alpha_base
        self.beta_base = beta_base
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        TP = (inputs * targets).sum()
        FP = ((1 - targets) * inputs).sum()
        FN = (targets * (1 - inputs)).sum()

        # Dynamically adjust alpha and beta based on FP/FN ratio
        fp_fn_ratio = FP / (FN + 1e-8)
        alpha = self.alpha_base * (1 + fp_fn_ratio) / (1 + fp_fn_ratio + 1e-8)
        beta = self.beta_base * (1 + 1 / (fp_fn_ratio + 1e-8)) / (1 + 1 / (fp_fn_ratio + 1e-8) + 1e-8)
        alpha = torch.clamp(alpha, 0.1, 0.9)
        beta = torch.clamp(beta, 0.1, 0.9)

        tversky = (TP + self.smooth) / (TP + alpha * FN + beta * FP + self.smooth)
        return 1 - tversky