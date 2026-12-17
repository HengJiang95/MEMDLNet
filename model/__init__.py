import re

from .MEMDLNet import MEMDLNet


def build_net(model_name):
    # Accept the names used by the original MEMDLNet checkpoints and scripts.
    match = re.fullmatch(r'(?:MEMDLNet|MEMDLNetVF|MEGDUNetVF)_([1-9][0-9]*)stg', model_name)
    if not match:
        raise ValueError("Use MEMDLNet_<N>stg, for example MEMDLNet_10stg.")
    return MEMDLNet(num_iterations=int(match.group(1)))
