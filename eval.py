import os
import time

import scipy.io as scio
import torch

from data import test_dataloader
from evaluation.evaluation_metric import compute_measure_test, prepare_pair
from model.config import A
from utils import Adder, load_weights


@torch.no_grad()
def _eval(model, args):
    load_weights(model, args.test_model)
    dataloader = test_dataloader(args)
    model.eval()
    device = next(model.parameters()).device
    psnr_adder, ssim_adder, rmse_adder, time_adder = Adder(), Adder(), Adder(), Adder()
    out, gt = [], []

    # 预热不计入耗时，也不重复读取整套测试集。
    for idx, (label, image) in enumerate(dataloader, 1):
        sino = A(image.to(device))
        if idx == 1:
            model(sino)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        pred = model(sino)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        time_adder(elapsed)

        pred, label, data_range = prepare_pair(pred, label.to(device), args.pet_max)
        psnr, ssim, rmse = compute_measure_test(pred, label, data_range)
        psnr_adder(psnr)
        ssim_adder(ssim)
        rmse_adder(rmse)
        out.append(pred[:, 0].cpu())
        gt.append(label[:, 0].cpu())
        print('%d iter  PSNR: %.2f  SSIM: %.3f  time: %.4f s' % (idx, psnr, ssim, elapsed))

    os.makedirs(args.result_dir, exist_ok=True)
    scio.savemat(os.path.join(args.result_dir, 'results.mat'),
                {'truth': torch.cat(gt).numpy(), 'pred': torch.cat(out).numpy()})
    print('Average PSNR %.2f dB  SSIM %.3f  RMSE %.4f  Time %.4f s'
          % (psnr_adder.average(), ssim_adder.average(), rmse_adder.average(), time_adder.average()))
