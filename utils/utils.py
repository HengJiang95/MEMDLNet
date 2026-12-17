import time


class Adder(object):
    def __init__(self):
        self.count = 0
        self.num = float(0)

    def reset(self):
        self.count = 0
        self.num = float(0)

    def __call__(self, num):
        self.count += 1
        self.num += num

    def average(self):
        return self.num / self.count


class Timer(object):
    def __init__(self, option='s'):
        self.tm = 0
        self.option = option
        if option == 's':
            self.devider = 1
        elif option == 'm':
            self.devider = 60
        else:
            self.devider = 3600

    def tic(self):
        self.tm = time.time()

    def toc(self):
        return (time.time() - self.tm) / self.devider


def check_lr(optimizer):
    for _, param_group in enumerate(optimizer.param_groups):
        lr = param_group['lr']
    return lr


def load_weights(model, path):
    import torch

    state = torch.load(path, map_location='cpu', weights_only=True)
    weights = state['model'] if 'model' in state else state
    weights = {key.removeprefix('module.'): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    return state
