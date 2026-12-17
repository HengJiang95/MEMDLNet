import numpy as np


# image size, angles, detector bins
GEOMETRIES = {
    'brainweb': (192, 180, 275),
    'sysu_child': (256, 180, 365),
}
pbeam = None
image_size = GEOMETRIES['brainweb'][0]


def set_geometry(name):
    from torch_radon import ParallelBeam

    global pbeam, image_size
    size, n_angles, bins = GEOMETRIES[name]
    angles = np.linspace(0, np.pi, n_angles, endpoint=False)
    pbeam = ParallelBeam(bins, angles, volume=(size, size))
    image_size = size


def A(x):
    return pbeam.forward(x)


def AT(y):
    return pbeam.backward(y)
