import torch

from evaluation.evaluation_metric import compute_measure, prepare_pair
from model.config import A
from utils import Adder


@torch.no_grad()
def _valid(model, valid_loader, criterion, args):
    model.eval()
    device = next(model.parameters()).device
    psnr_adder, rmse_adder, val_loss_adder = Adder(), Adder(), Adder()

    for label, image in valid_loader:
        label, image = label.to(device), image.to(device)
        pred = model(A(image))
        loss, _ = criterion(pred, label)
        val_loss_adder(loss.item())

        pred, label, data_range = prepare_pair(pred, label, args.pet_max)
        psnr, rmse = compute_measure(pred, label, data_range)
        psnr_adder(psnr)
        rmse_adder(rmse)

    return psnr_adder.average(), rmse_adder.average(), val_loss_adder.average()
