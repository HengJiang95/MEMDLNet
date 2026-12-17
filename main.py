import argparse
import os
import random
import re

import numpy as np
import torch


def main(args):
    from model import build_net
    from model.config import set_geometry

    if not torch.cuda.is_available():
        raise RuntimeError("MEMDLNet needs CUDA and a working Torch Radon installation.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    set_geometry(args.geometry)
    model = build_net(args.model_name).cuda()
    print("Trainable parameters: %d" % sum(p.numel() for p in model.parameters() if p.requires_grad))

    if args.mode == 'train':
        from train import _train
        os.makedirs(args.model_save_dir, exist_ok=True)
        _train(model, args)
    else:
        from eval import _eval
        _eval(model, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', default='MEMDLNet_10stg')
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--mode', default='train', choices=['train', 'test'])
    parser.add_argument('--geometry', default='brainweb', choices=['brainweb', 'sysu_child', 'cmpanet'])
    parser.add_argument('--data_format', default='h5', choices=['h5', 'npy'])
    parser.add_argument('--dose', default='D50', help='filename suffix after input')
    parser.add_argument('--pet_max', type=float, default=None, help='default: 10 for HDF5, 1 for normalized NPY')
    parser.add_argument('--output_dir', default='')
    parser.add_argument('--seed', type=int, default=9527)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0.05)
    parser.add_argument('--num_epoch', type=int, default=100)
    parser.add_argument('--print_freq', type=int, default=500)
    parser.add_argument('--num_worker', type=int, default=4)
    parser.add_argument('--save_freq', type=int, default=1)
    parser.add_argument('--valid_freq', type=int, default=1)
    parser.add_argument('--warmup_epochs', type=int, default=3)
    parser.add_argument('--resume', default='', help='model.pkl from the new training framework')
    parser.add_argument('--pretrained_model', default='', help='initialize training from weights only')
    parser.add_argument('--test_model', default='')
    args = parser.parse_args()

    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.dose):
        parser.error('--dose must contain only letters, digits, underscores or hyphens')
    if args.mode == 'test' and not args.test_model:
        parser.error('--test_model is required for test mode')
    if args.resume and args.pretrained_model:
        parser.error('use either --resume or --pretrained_model')
    if min(args.batch_size, args.num_epoch, args.valid_freq, args.save_freq, args.print_freq) < 1:
        parser.error('batch size, epoch count and frequencies must be positive')
    if min(args.num_worker, args.warmup_epochs) < 0 or not np.isfinite(args.learning_rate) or args.learning_rate < 1e-6:
        parser.error('workers and warmup must be nonnegative; learning rate must be finite and at least 1e-6')
    if args.pet_max is None:
        args.pet_max = 10.0 if args.data_format == 'h5' else 1.0
    if not np.isfinite(args.pet_max) or args.pet_max <= 0:
        parser.error('--pet_max must be positive and finite')
    output_dir = args.output_dir or os.path.join('results', args.geometry, args.dose, args.model_name)
    args.model_save_dir = os.path.join(output_dir, 'weights')
    args.result_dir = os.path.join(output_dir, 'result_image')
    main(args)
