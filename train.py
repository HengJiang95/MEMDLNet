import math
import os
import shutil

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import train_dataloader, valid_dataloader
from loss.losses import MEMDLoss
from model.config import A
from utils import Adder, Timer, check_lr, load_weights
from valid import _valid


def _train(model, args):
    device = next(model.parameters()).device
    criterion = MEMDLoss().to(device)
    train_loader = train_dataloader(args)
    valid_loader = valid_dataloader(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.95), weight_decay=args.weight_decay, eps=1e-8)

    # 与 CMPANet 一样按 epoch warmup + cosine；首轮使用非零学习率。
    warmup = min(args.warmup_epochs, args.num_epoch - 1)
    lr_floor = 1e-6 / args.learning_rate

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, args.num_epoch - warmup - 1))
        return lr_floor + (1 - lr_floor) * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    epoch = 1
    best_psnr, best_epoch = float('-inf'), 0
    run_config = {name: getattr(args, name) for name in (
        'model_name', 'geometry', 'data_format', 'dose', 'pet_max', 'batch_size',
        'learning_rate', 'weight_decay', 'num_epoch', 'warmup_epochs', 'seed')}
    run_config['data_dir'] = os.path.normcase(os.path.realpath(args.data_dir))
    if args.resume:
        state = load_weights(model, args.resume)
        if not {'optimizer', 'scheduler', 'rng_state', 'epoch', 'run_config'} <= state.keys():
            raise ValueError('Resume requires the new model.pkl; use --pretrained_model for old weights.')
        if state['run_config'] != run_config:
            raise ValueError('Resume requires the same data, model and learning rate configuration.')
        if state['best_epoch'] > 0:
            source = os.path.join(os.path.dirname(os.path.abspath(args.resume)), 'Best.pkl')
            target = os.path.join(args.model_save_dir, 'Best.pkl')
            if not os.path.samefile(os.path.dirname(source), args.model_save_dir):
                shutil.copy2(source, target)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng_state'])
        if state.get('cuda_rng_state') is not None:
            torch.cuda.set_rng_state(state['cuda_rng_state'], device)
        epoch = state['epoch'] + 1
        best_psnr, best_epoch = state['best_psnr'], state['best_epoch']
    elif args.pretrained_model:
        load_weights(model, args.pretrained_model)

    with SummaryWriter(log_dir=os.path.join(args.model_save_dir, '..', 'runs')) as writer:
        for epoch_idx in range(epoch, args.num_epoch + 1):
            model.train()
            epoch_loss, epoch_pixel = Adder(), Adder()
            epoch_timer = Timer('m')
            epoch_timer.tic()
            progress = tqdm(train_loader, desc=f'Epoch {epoch_idx}/{args.num_epoch}')
            for iter_idx, (label, image) in enumerate(progress, 1):
                image = image.to(device, non_blocking=True)
                label = label.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                pred = model(A(image))
                loss, loss_content = criterion(pred, label)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
                optimizer.step()
                epoch_loss(loss.item())
                epoch_pixel(loss_content.item())
                if iter_idx % args.print_freq == 0:
                    step = iter_idx + (epoch_idx - 1) * len(train_loader)
                    writer.add_scalar('Pixel Loss', loss_content.item(), step)
                    writer.add_scalar('Total Loss', loss.item(), step)
                    progress.set_postfix(loss=loss.item(), lr=check_lr(optimizer))

            print('EPOCH: %02d  Time: %.2f min  Pixel Loss: %.6f  Total Loss: %.6f'
                  % (epoch_idx, epoch_timer.toc(), epoch_pixel.average(), epoch_loss.average()))
            if epoch_idx % args.valid_freq == 0 or epoch_idx == args.num_epoch:
                val_psnr, val_rmse, val_loss = _valid(model, valid_loader, criterion, args)
                writer.add_scalar('PET_PSNR', val_psnr, epoch_idx)
                writer.add_scalars('Loss_Curve', {'Train_Loss': epoch_loss.average(), 'Valid_Loss': val_loss}, epoch_idx)
                if val_psnr >= best_psnr:
                    best_psnr, best_epoch = val_psnr, epoch_idx
                    torch.save({'model': model.state_dict()}, os.path.join(args.model_save_dir, 'Best.pkl'))
                print('Validation PSNR %.2f dB  RMSE %.4f  Loss %.6f  Best epoch %d'
                      % (val_psnr, val_rmse, val_loss, best_epoch))

            if epoch_idx % args.save_freq == 0:
                torch.save({'model': model.state_dict()},
                           os.path.join(args.model_save_dir, 'model_%d.pkl' % epoch_idx))
            scheduler.step()
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'rng_state': torch.get_rng_state(),
                        'cuda_rng_state': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                        'epoch': epoch_idx, 'best_psnr': best_psnr, 'best_epoch': best_epoch,
                        'run_config': run_config},
                       os.path.join(args.model_save_dir, 'model.pkl'))

    torch.save({'model': model.state_dict()}, os.path.join(args.model_save_dir, 'Final.pkl'))
