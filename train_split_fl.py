from models.SplitFL import SplitFL
import torch
from utils.tool import save_file_to_json, MyLog, float_to_str, str_to_bool, LrUpdator
from models.FederatedData import FederatedDataset
import argparse
from models.Model import get_model
import pickle


parser = argparse.ArgumentParser()

parser.add_argument('--seed', type=int, default=3)

parser.add_argument('--client_num', type=int, default=10)
parser.add_argument('--client_cmp', type=int, default=1)
parser.add_argument('--server_cmp', type=int, default=1)
parser.add_argument('--use_data', type=str, default='mnist')
parser.add_argument('--use_model', type=str, default='mlp')
parser.add_argument('--lr', type=float, default=0.005)
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--alpha', type=float, default=0.5)
parser.add_argument('--epochs', type=int, default=80)
parser.add_argument('--iid', type=str_to_bool, default=True)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--momentum', type=float, default=0.5)
parser.add_argument('--stop_time', type=float, default=1000)
parser.add_argument('--optimizer_name', type=str, default='sgd')

args = parser.parse_args()

torch.cuda.empty_cache()
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

client_num = args.client_num
client_cmp = args.client_cmp
server_cmp = args.server_cmp
use_data = args.use_data
use_model = args.use_model
optimizer_name = args.optimizer_name
lr = args.lr
if args.device < 0:
    device = 'cpu'
else:
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
iid = args.iid
alpha = args.alpha
epoch = args.epochs
momentum = args.momentum

# 文件命名规范SplitFL_{client_num}_{client_cmp}_{server_cmp}_{use_model}_{use_data}_{lr}_{iid}_{alpha}
file_name = f"SplitFL_{client_num}_{client_cmp}_{server_cmp}_{use_model}_{use_data}_{float_to_str(lr)}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{float_to_str(momentum)}"
log_file_path = f"./v_25_7_28/log_file/{file_name}.out"
data_file = f"./v_25_7_28/data_anls/{file_name}.jsonl"
param_file = f"./v_25_7_28/param/{file_name}.pkl"

if args.debug:
    log_file = 'debug.out'
    data_file = 'debug.jsonl'
    args.batch_size = 1

glob_client_model, glob_server_model = get_model(use_data, use_model, True)

data = FederatedDataset(use_data, client_num, is_iid=iid, alpha=alpha, ratios=[1 / client_num] * client_num)
my_log = MyLog(log_file_path)
split_fl = SplitFL(client_num, client_cmp, server_cmp, use_data, use_model,
                   lr, device, glob_client_model, glob_server_model, stop_time=args.stop_time, optimizer_name=optimizer_name)

lr_updator = LrUpdator(lr, target_round= epoch)

if use_data == "mnist":
    lr_update_func = None
else:
    lr_update_func = lr_updator.get_lr

split_fl.train(epoch, data.train_datas, data.test_dataset, my_log, args.batch_size, data_file, momentum, lr_update_strategy=lr_update_func)

if not args.debug:
    with open(param_file, 'wb') as f:
        pickle.dump(split_fl, f)
