import argparse
import torch
from utils.tool import float_to_str, save_file_to_json, str_to_bool
from models.FederatedData import FederatedDataset
from models.FedProxNew import FedProxNew, ClientConfig
from models.Model import get_model
from utils.tool import MyLog, heterogeneous_strategy_dict, get_learning_rate
from models.MyRamFed import gen_client_cmp
import pickle


def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--local_ep', type=int, default=30, help='number of rounds of training')
    parser.add_argument('--epochs', type=int, default=30, help='number of communication rounds')
    parser.add_argument('--client_num', type=int, default=10, help='number of total clients')
    parser.add_argument('--lr', type=float, default=0.005, help='learning rate')
    parser.add_argument('--C', type=float, default=0.5, help='sampling rate')
    parser.add_argument('--mu', type=float, default=0.01, help='proximal term constant')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--step_size', type=int, default=10, help='step size')
    parser.add_argument('--gamma', type=float, default=0.1, help='learning rate decay per global round')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--client_cmp', type=int, default=1)
    parser.add_argument('--use_model', type=str, default='mlp')
    parser.add_argument('--iid', type=str_to_bool, default=True)
    parser.add_argument('--use_data', type=str, default='mnist')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--momentum', type=float, default=0.5)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--stop_time', type=float, default=1000)

    args = parser.parse_args()

    return args

args = args_parser()

seed = args.seed
client_num = args.client_num
use_data = args.use_data
iid = args.iid
alpha = args.alpha
momentum = args.momentum
prob = [0.8 for _ in range(client_num)]
use_model = args.use_model
if args.device < 0:
    device = torch.device('cpu')
else:
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
lr = args.lr
batch_size = args.batch_size
local_ep = 5
mu = args.mu
C = args.C
gamma = args.gamma
learning_rate_decay = [0 for _ in range(client_num)]
client_cmp = args.client_cmp
client_cmp_array = gen_client_cmp(client_num, heterogeneous_strategy_dict[client_cmp])
epochs = args.epochs

# 文件命名规则FedProx_{client_num}_{use_model}_{use_data}_{iid}_{alpha}_{mu}_{gamma}_{client_cmp}_{is_slow_threshold}
file_name = f"FedProx_{client_num}_{use_model}_{use_data}_{'iid' if iid else 'non-iid'}_{float_to_str(alpha)}_{float_to_str(mu)}_{float_to_str(gamma)}_{client_cmp}"

log_file = f"./v_25_7_28/log_file/{file_name}.out"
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
    data = FederatedDataset(use_data, client_num, is_iid=iid, alpha=alpha, ratios=[1 / client_num] * client_num)
    client_config = ClientConfig(batch_size, lr, momentum, local_ep, device, mu, client_cmp)
    my_log = MyLog(log_file)
    glob_model = get_model(use_data, use_model)
    fed_prox = FedProxNew(glob_model, 
                          client_num, 
                          C, 
                          device, 
                          client_config, 
                          client_cmp_array, 
                          stop_time=args.stop_time)
    if use_data == "mnist":
        lr_update_func = None
    else:
        lr_update_func = get_learning_rate
    fed_prox.train(data.train_datas, data.test_dataset, epochs, MyLog(log_file), data_file, lr_update_strategy=lr_update_func)
