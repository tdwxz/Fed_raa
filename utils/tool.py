import copy
import json
import torchvision
import zlib
import base64
import re
import torch.nn
import os
import math
from typing import Optional


class LrUpdator:

    def __init__(
        self,
        initial_lr: float,
        min_lr: float = 1e-4,
        total_rounds: Optional[int] = None,
        target_round: Optional[int] = None,
        mode: str = "exp_target",  # exp_target | cosine | step
        decay_step: int = 50,
        warmup_rounds: int = 0,
    ):
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_rounds = total_rounds
        self.target_round = target_round
        self.mode = mode
        self.decay_step = decay_step
        self.warmup_rounds = warmup_rounds
        # 预计算指数衰减基数
        if mode == "exp_target":
            if target_round is None:
                raise ValueError("exp_target 需要 target_round")
            self.decay = (min_lr / initial_lr) ** (1 / target_round)
        elif mode == "step":
            self.step_decay = 0.95  # 可参数化

    def get_lr(self, round_idx: int):
        # 预热
        if self.warmup_rounds > 0 and round_idx < self.warmup_rounds:
            return self.initial_lr * (round_idx + 1) / self.warmup_rounds
        if self.mode == "exp_target":
            lr = self.initial_lr * (self.decay ** round_idx)
        elif self.mode == "cosine":
            if self.total_rounds is None:
                raise ValueError("cosine 需要 total_rounds")
            t = min(round_idx, self.total_rounds)
            cos_term = 0.5 * (1 + math.cos(math.pi * t / self.total_rounds))
            lr = self.min_lr + (self.initial_lr - self.min_lr) * cos_term
        elif self.mode == "step":
            k = round_idx // self.decay_step
            lr = self.initial_lr * (self.step_decay ** k)
        else:
            lr = self.initial_lr
        return max(lr, self.min_lr)


heterogeneous_strategy_dict = {
    # 异构级别: 异构策略(算力为1.0的设备占0.4)
    1: {1.0: 0.5, 3.0: 0.4, 4.0: 0.1, 5.0: 0.0},  # 设备算力总体最弱，beta = 0.9
    2: {1.0: 0.4, 3.0: 0.3, 4.0: 0.2, 5.0: 0.1},
    3: {1.0: 0.25, 3.0: 0.25, 4.0: 0.25, 5.0: 0.25},
    4: {1.0: 0.1, 3.0: 0.2, 4.0: 0.3, 5.0: 0.4},
    5: {1.0: 0.0, 3.0: 0.1, 4.0: 0.4, 5.0: 0.5},  # beta = 0.1
}


def str_to_bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise Exception(f"str_to_bool error {v}")


def save_file_to_json(data: dict, file_path: str):
    """
    把字典存入文件，去除上面的预处理
    :param data:
    :param file_path:
    :return:
    """
    s = json.dumps(data)
    s = s.encode('utf-8')
    s = zlib.compress(s)
    s = base64.b64encode(s)
    with open(file_path, 'a+') as f:
        f.write(s.decode('utf8') + '\n')


def read_json_file(file_path):
    """
    读取jsonl文件
    :param file_path:
    :return:
    """
    with open(file_path, 'r') as file:
        data = file.read().split('\n')
    res = []
    for d in data[:-1]:
        d_json = zlib.decompress(base64.b64decode(d))
        res.append(json.loads(d_json.decode('utf8')))
    return res


class MyLog:
    def __init__(self, filename):
        self.file = open(filename, 'a+', encoding='utf-8')

    def print(self, content='', end='\n'):
        if content is not None:
            content = str(content)
        print(content)
        self.file.write(content + end)
        self.file.flush()

    def close(self):
        self.file.close()


def float_to_str(f: float):
    return str(f).replace('.', 'd')


def read_jsonl(file_path):
    res = []
    out: list[dict] = read_json_file(file_path)
    epochs, accs, server_times, losses = [], [], [], []
    glob_info = None
    for i in range(len(out)):
        if out[i].get('client_num') is not None:
            if glob_info is None:
                glob_info = out[i]
            else:
                res.append(copy.deepcopy({
                    'glob_info': glob_info,
                    'epoch': epochs,
                    'acc': accs,
                    'loss': losses,
                    'server_time': server_times
                }))
                glob_info = out[i]
                epochs.clear()
                accs.clear()
                losses.clear()
                server_times.clear()
        else:
            epochs.append(out[i]['epoch'])
            accs.append(out[i]['acc'])
            server_times.append(out[i]['server_time'])
            losses.append(out[i]['loss'])
    res.append({
        'glob_info': glob_info,
        'epoch': epochs,
        'acc': accs,
        'loss': losses,
        'server_time': server_times
    })
    return res


def trans_txt_to_json(file_path, save_file_path):
    dic = {
        'server': []
    }
    pattern = re.compile(r"epoch: (\d+), server_time: (\d+\.\d+), acc: (\d+\.\d+), loss: (\d+\.\d+)")
    with open(file_path, 'r') as file:
        for line in file:
            match = pattern.search(line)
            if match:
                epoch = int(match.group(1))
                server_time = float(match.group(2))
                acc = float(match.group(3))
                loss = float(match.group(4))
                dic['server'].append((server_time, acc, loss))
                print(f'epoch: {epoch}')
    save_file_to_json(dic, save_file_path)


def compute_convolution_image_size(high, width, convs: list[tuple]):
    """
    用于计算高度为high，长度为width的图片经过一系列conv和pool后的图片大小
    @param high:
    @param width:
    @param convs: [(kernel_size, padding, stride)]
    @return:
    """
    for kernel_size, padding, stride in convs:
        high = (high - kernel_size + 2 * padding) / stride + 1
        width = (width - kernel_size + 2 * padding) / stride + 1
    return high, width


def generate_mat_size_from_layer_name(net: torch.nn.Module, layer_names: list) -> dict[str, tuple]:
    """
    根据需要分割的网络层名称，生成mat_size矩阵
    @param net: 神经网络
    @param layer_names: 网络层名称
    @return: res  每个网络层名称及其对应的形状
    """
    res = {}
    state = net.state_dict()
    for layer_name in layer_names:
        lst = []
        for i in state[layer_name].shape:
            lst.append(i)
        res[layer_name] = tuple(lst)
    return res


def create_file_path(file_path):
    """
    如果文件的文件夹路径不存在，那么创建文件夹路径
    """
    if os.path.exists(os.path.dirname(file_path)):
        os.mkdir(os.path.dirname(file_path))


if __name__ == '__main__':
    # net = torchvision.models.resnet18(weights=False, num_classes=200)
    # print(generate_mat_size_from_layer_name(net, models.Model.RESNET_CUT_LAYER_NAMES))
    create_file_path("./log/test/hello.txt")
