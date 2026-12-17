from torch import nn
from pytorch_msssim import SSIM

from model.FDL import FDL


class MEMDLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.fdl = FDL(loss_weight=0.4, alpha=2, patch_factor=2,
                       ave_spectrum=True, log_matrix=True, batch_matrix=True)
        self.ssim = SSIM(win_size=7, win_sigma=1.5, data_range=1.,
                         size_average=True, channel=1)

    def forward(self, pred, label):
        loss_content = self.mse(pred, label)
        loss = loss_content + self.fdl(pred, label) + 0.001 * (1 - self.ssim(pred, label))
        return loss, loss_content
