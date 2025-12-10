import torch
from models.FederatedData import FederatedDataset
from models.PrunFL import PrunFed
from utils.tool import MyLog, save_file_to_json, float_to_str, str_to_bool, get_learning_rate
import argparse
from models.Model import get_model
import pickle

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
parser.add_argument('--K', type=int, default=100)
parser.add_argument('--c', type=int, default=1)
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--local_ep', type=int, default=5)
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--stop_time', type=float, default=1000)
torch.cuda.empty_cache()

args = parser.parse_args()

seed = args.seed
client_num = args.client_num
iid = args.iid
alpha = args.alpha
momentum = args.momentum
client_cmp = args.client_cmp
lr = args.lr
use_model = args.use_model
use_data = args.use_data
batch_size = args.batch_size
K = args.K
c = args.c
if args.device < 0:
    device = torch.device('cpu')
else:
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')


# 文件命名规则PrunFed_客户端数量_客户端异构能力_iid_alpha_{use_model}_{use_data}_c
file_name = f"PrunFed_{client_num}_{client_cmp}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{use_model}_{use_data}_{float_to_str(c)}_{float_to_str(lr)}"
log_file_path = f'./v_25_7_28/log_file/{file_name}.out'
data_file = f"./v_25_7_28/data_anls/{file_name}.jsonl"
param_file = f"./v_25_7_28/param/{file_name}.pkl"

if args.debug:
    log_file = 'debug.out'
    data_file = 'debug.jsonl'
    batch_size = 1

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    # 准备数据
    data = FederatedDataset(use_data, client_num, is_iid=iid, alpha=alpha, ratios=[1 / client_num] * client_num)

    log = MyLog(log_file_path)

    glob_model = get_model(use_data, use_model)
    ts = {}
    for name, param in glob_model.state_dict().items():
        if name.endswith('.weight'):
            ts[name] = torch.ones_like(param).to(device)

    prun_fed = PrunFed(client_num, 
                       lr, 
                       batch_size, 
                       args.local_ep, 
                       device, 
                       momentum, 
                       use_model, 
                       use_data, 
                       K, 
                       c,
                        ts, 
                       client_cmp, 
                       glob_model,
                       stop_time=args.stop_time)
    
    
    if use_data == "mnist":
        lr_update_func = None
    else:
        lr_update_func = get_learning_rate
    
    prun_fed.train(data.train_datas, data.test_dataset, log, data_file, lr_update_strategy=lr_update_func)
