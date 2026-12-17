import torch
import torch.nn.functional as F
from math import exp


def prepare_pair(pred, label, pet_max):
    pred = pred.mul(pet_max).clamp(0, pet_max)
    label = label.mul(pet_max).clamp(0, pet_max)
    data_range = (label.max() - label.min()).item()
    return pred, label, data_range if data_range > 0 else pet_max


def compute_measure(pred, label, data_range):
    mse = (pred - label).square().mean()
    psnr = 10 * torch.log10(data_range ** 2 / mse).item()
    return psnr, mse.sqrt().item()


def compute_measure_test(pred, label, data_range):
    psnr, rmse = compute_measure(pred, label, data_range)
    ssim = compute_SSIM(pred, label, data_range)
    return psnr, ssim, rmse


def compute_SSIM(img1, img2, data_range, window_size=11):
    # Gaussian SSIM，与 CMPANet 一样使用零填充。
    sigma = 1.5
    gauss = img1.new_tensor([exp(-(i - window_size // 2) ** 2 / (2 * sigma ** 2))
                            for i in range(window_size)])
    gauss /= gauss.sum()
    window = torch.outer(gauss, gauss)[None, None]
    padding = window_size // 2
    mu1 = F.conv2d(img1, window, padding=padding)
    mu2 = F.conv2d(img2, window, padding=padding)
    mu1_sq, mu2_sq, mu12 = mu1.square(), mu2.square(), mu1 * mu2
    sigma1_sq = F.conv2d(img1.square(), window, padding=padding) - mu1_sq
    sigma2_sq = F.conv2d(img2.square(), window, padding=padding) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padding) - mu12
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    score = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return score.mean().item()
