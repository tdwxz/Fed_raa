import pickle

from models.FedAvg import FedAvg, ClientConfig
import torch
from utils.tool import MyLog, save_file_to_json, float_to_str, str_to_bool
import argparse
from models.Model import get_model
from models.FederatedData import FederatedDataset
from utils.tool import get_learning_rate

parser = argparse.ArgumentParser()

parser.add_argument('--seed', type=int, default=3)
parser.add_argument('--client_num', type=int, default=10)
parser.add_argument('--iid', type=str_to_bool, default=True)
parser.add_argument('--alpha', type=float, default=0.5)
parser.add_argument('--momentum', type=float, default=0.5)
parser.add_argument('--client_cmp', type=int, default=1)
parser.add_argument('--lr', type=float, default=0.005)
parser.add_argument('--use_data', type=str, default='mnist')
parser.add_argument('--use_model', type=str, default='mlp')
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--stop_time', type=float, default=1000)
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
use_model = args.use_model
use_data = args.use_data
iid = args.iid
lr = args.lr
alpha = args.alpha
file_name = f"fed_avg_{use_model}_{use_data}_{client_cmp}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{float_to_str(lr)}"
log_file = f'./v_25_7_28/log_file/{file_name}.out'
data_file = f'./v_25_7_28/data_anls/{file_name}.jsonl'
param_file = f'./v_25_7_28/param/{file_name}.pkl'
if args.device < 0:
    device = torch.device('cpu')
else:
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
batch_size = args.batch_size
local_ep = 5
momentum = args.momentum
epochs = args.epochs

if args.debug:
    log_file = 'debug.out'
    data_file = 'debug.jsonl'
    batch_size = 1

client_config = ClientConfig(client_num, lr, batch_size,
                             client_cmp,
                             local_ep, momentum, device)
data = FederatedDataset(use_data, client_num, ratios=[1 / client_num] * client_num, is_iid=iid, alpha=alpha)

glob_model = get_model(use_data, use_model)

fed_avg = FedAvg(client_num, use_model, use_data, data.train_datas, data.test_dataset, client_config, glob_model, stop_time=args.stop_time)
if use_data == "mnist":
    lr_update_func = None
else:
    lr_update_func = get_learning_rate
train_data = fed_avg.train(epochs, MyLog(log_file), data_file, lr_update_strategy=lr_update_func)
