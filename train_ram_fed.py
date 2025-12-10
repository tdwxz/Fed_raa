from models.Nets import MLP, CNNMnist, CNNCifar
import torch
import configparser
from models.FederatedData import FederatedDataset
from utils.tool import MyLog, save_file_to_json, float_to_str, heterogeneous_strategy_dict, str_to_bool, get_learning_rate
from models.Model import get_model, MAT_NAME
from models.RamFed import RamFed, ClientConfig
import argparse
import pickle


torch.cuda.empty_cache()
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
parser.add_argument('--train_model_type', type=str, default='L')
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--local_ep', type=int, default=5)
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--stop_time', type=float, default=1000)

torch.cuda.empty_cache()

args = parser.parse_args()

torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


if __name__ == '__main__':

    file_name = f"RamFed_{args.client_num}_{args.client_cmp}_{args.use_model}_{args.use_data}_{'iid' if args.iid else 'non-iid'}_{float_to_str(args.alpha)}_{float_to_str(args.lr)}_{args.train_model_type}"
    log_file = f"./v_25_7_28/log_file/{file_name}.out"
    data_file = f"./v_25_7_28/data_anls/{file_name}.jsonl"
    param_file = f"./v_25_7_28/param/{file_name}.pkl"

    if args.debug:
        log_file = 'debug.out'
        data_file = 'debug.jsonl'
        args.batch_size = 1

    # 准备数据
    data = FederatedDataset(args.use_data, args.client_num, is_iid=args.iid, alpha=args.alpha, ratios=[1 / args.client_num] * args.client_num)
    img_size = data.train_dataset[0][0].shape

    net_glob = get_model(args.use_data, args.use_model)

    # 建立日志打印文件
    # my_log = MyLog(log_file)
    # 是否使用显卡
    args.device = torch.device('cuda:{}'.format(args.device) if torch.cuda.is_available() and args.device != -1 else 'cpu')

    client_config = ClientConfig(args.lr,
                                 args.batch_size,
                                 args.local_ep,
                                 args.momentum,
                                 args.device
                                 )

    ram_fed = RamFed(
        args.use_data,
        args.use_model,
        net_glob,
        args.client_num,
        heterogeneous_strategy_dict[args.client_cmp],
        args.train_model_type,
        None,
        MAT_NAME[args.use_model][args.use_data],
        args.epochs,
        client_config,
        data_file,
        stop_time=args.stop_time
    )
    
    if use_data == "mnist":
        lr_update_func = None
    else:
        lr_update_func = get_learning_rate

    ram_fed.train(data.train_datas, data.test_dataset, MyLog(log_file), data_file=data_file, lr_update_stratgey=lr_update_func)
    
    
