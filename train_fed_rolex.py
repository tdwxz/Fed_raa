import pickle

from models.FedRolex import FedRolex
import torch
from utils.tool import MyLog, save_file_to_json, float_to_str, str_to_bool, LrUpdator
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
file_name = f"fed_rolex_{use_model}_{use_data}_{client_cmp}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{float_to_str(lr)}"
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

if args.client_capacity_type == 0:
    client_capacities = random.choices([1.0, 0.75, 0.5, 0.25], k = client_num)

if args.debug:
    log_file = "debug.out"
    data_file = "debug.jsonl"
    batch_size = 1

data = FederatedDataset(
    use_data, client_num, ratios=[1 / (client_num * client_ratio)] * client_num, is_iid=iid, alpha=alpha
)

client_comp = []
for idx in range(client_num):
    if client_capacities[idx] == 0.25:
        client_comp.append(1.0)
    elif client_capacities[idx] == 0.5:
        client_comp.append(3.0)
    elif client_capacities[idx] == 0.75:
        client_comp.append(4.0)
    else:
        client_comp.append(5.0)

glob_model = get_model(use_data, use_model)
glob_model.to(device)

fed_rolex = FedRolex(
    client_num=client_num,
    client_rate=client_ratio,
    global_net=glob_model,
    client_capacities=client_capacities,
    client_comp=client_comp,
    dataset_name=use_data,
    model_name=use_model,
    learning_rate=0.0005,  # 与 MyRamFed.args.lr 一致
    local_ep=10,  # 与 MyRamFed.args.local_ep 一致
    momentum=0.9,
    batch_size=128,  # 与 MyRamFed.args.local_bs 一致
    device=device,
    # —— 下面这些就是“除了模型外的变量一致”所需对齐的关键 ——
    optimizer="adamw",
    weight_decay=0.05,
    label_smoothing=0.1,
    warmup_local_epochs=1,
    eta_min_factor=0.1,
    use_amp=None,  # None 表示：CUDA 上自动开启 AMP
    verbose=False,
)

lr_updator = LrUpdator(lr, target_round=epochs)

if use_data == "mnist":
    lr_update_func = None
else:
    lr_update_func = lr_updator.get_lr

fed_rolex.train(
    epochs,
    train_data=data.train_datas,
    test_data=data.test_dataset,
    log=MyLog(log_file),
    data_file=data_file,
    lr_update_strategy=lr_update_func
)
