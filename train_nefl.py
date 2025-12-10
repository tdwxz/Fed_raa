import pickle

from models.NeFL import NeFL
import torch
from utils.tool import (
    MyLog,
    save_file_to_json,
    float_to_str,
    str_to_bool,
    LrUpdator
)
import argparse
from models.Model import get_model
from models.FederatedData import FederatedDataset
import random


parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--client_num", type=int, default=10)
parser.add_argument("--iid", type=str_to_bool, default=True)
parser.add_argument("--alpha", type=float, default=0.5)
parser.add_argument("--momentum", type=float, default=0.5)
parser.add_argument("--client_cmp", type=int, default=3)
parser.add_argument("--lr", type=float, default=0.005)
parser.add_argument("--use_data", type=str, default="mnist")
parser.add_argument("--use_model", type=str, default="mlp")
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--debug", type=bool, default=False)
parser.add_argument("--stop_time", type=float, default=1000)
parser.add_argument("--client_capacity_type", type=int, default=0)
parser.add_argument("--client_ratio", type=float, default=0.1)
parser.add_argument("--local_ep", type=int, default=5)
torch.cuda.empty_cache()

args = parser.parse_args()

seed = args.seed
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


"""
============================ 参数 ============================
"""

client_num = args.client_num
client_cmp = args.client_cmp
client_ratio = args.client_ratio
use_model = args.use_model
use_data = args.use_data
iid = args.iid
lr = args.lr
alpha = args.alpha
file_name = f"fed_nefl_{use_model}_{use_data}_{client_cmp}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{float_to_str(lr)}"
log_file = f"./v_25_7_28/log_file/{file_name}.out"
data_file = f"./v_25_7_28/data_anls/{file_name}.jsonl"
param_file = f"./v_25_7_28/param/{file_name}.pkl"
if args.device < 0:
    device = torch.device("cpu")
else:
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
batch_size = args.batch_size
local_ep = 5
momentum = args.momentum
epochs = args.epochs

if args.debug:
    log_file = "debug.out"
    data_file = "debug.jsonl"
    batch_size = 1

data = FederatedDataset(
    use_data,
    client_num,
    ratios=[1 / (client_num * client_ratio)] * client_num,
    is_iid=iid,
    alpha=alpha,
)

glob_model = get_model(use_data, use_model)
glob_model.to(device)

submodel_configs = {
    1: {"width_scale": 1.0, "depth_scale": 0.25},
    2: {"width_scale": 1.0, "depth_scale": 0.5},
    3: {"width_scale": 1.0, "depth_scale": 0.75},
    4: {"width_scale": 1.0, "depth_scale": 1.0},
}

client_capabilities = random.choices(list(submodel_configs.keys()), k=client_num)
client_comp = []

for client_cap in client_capabilities:
    if client_cap == 1:
        client_comp.append(1.0)
    elif client_cap == 2:
        client_comp.append(3.0)
    elif client_cap == 3:
        client_comp.append(4.0)
    elif client_cap == 4:
        client_comp.append(5.0)
    else:
        raise RuntimeError(f"Unknown client capability: {client_cap}")

nefl = NeFL(
    client_num=client_num,
    client_rate=client_ratio,
    submodel_configs=submodel_configs,
    client_capabilities=client_capabilities,
    global_net=glob_model,
    client_comp=client_comp,
    dataset_name=use_data,
    model_name=use_model,
    learning_rate=lr,
    local_ep=local_ep,
    momentum=momentum,
    batch_size=batch_size,
    device=device,
)

lr_updator = LrUpdator(lr, target_round=epochs)


if use_data == 'mnist':
    lr_update_func = None
else:
    lr_update_func = lr_updator.get_lr

nefl.train(
    epochs,
    train_datas=data.train_datas,
    test_data=data.test_dataset,
    log=MyLog(log_file),
    data_file=data_file,
    lr_update_strategy=lr_update_func,
)
