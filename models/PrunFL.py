"""
运行流程：
1. 初始化每个客户端的重要性度量（开始每个客户端都为空集）
2. 服务器根据每个客户端的重要性度量生成mask，进一步剪切参数，再把剪切后的模型发送给客户端
3. 每个客户端本地训练，完成后把更新继续mask
4. 客户端对没有mask的更新每个元素取平方，得到重要性度量，放入自己的重要性集合中
5. 服务器接收到所有的更新，
    如果没有到指定代数，那么聚合后把全局模型返回给客户端
    如果到了指定代数，那么重新配置，得到新的mask


算法二：需要设置阈值P来保留某些参数
1. 计算T和和delta M，得到裁切阈值
2. 根据参数的主要性（重要性度量 / 数值对应的时间代价）排序
3. 满足阈值的参数保留
"""
import time

import torch
import copy

from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.test import test_img
from utils.tool import MyLog, heterogeneous_strategy_dict, save_file_to_json
from models.MyRamFed import gen_client_cmp
from models.Model import get_model
from models.FederatedData import FederatedDataset
from torch.cuda import amp as torch_amp  # NEW
import torch.nn as nn


class LocalUpdate:
    def __init__(
        self,
        learning_rate,
        batch_size,
        local_ep,
        device,
        momentum,
        dataset,
        optimizer_name="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=False,
        verbose=False,
    ):
        self.local_ep = int(local_ep)
        self.loss_func = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.device = device
        self.learning_rate = float(learning_rate)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.optimizer_name = optimizer_name.lower()
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)
        self.ldr_train = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def _build_optimizer(self, net):
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(
                net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999),
            )
        elif self.optimizer_name == "adam":
            return torch.optim.Adam(
                net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999),
            )
        else:
            return torch.optim.SGD(
                net.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay,
            )

    def _build_scheduler(self, optimizer):
        total_e = self.local_ep
        warm = max(0, min(self.warmup_local_epochs, total_e))
        scheds, miles = [], []
        if warm > 0:
            scheds.append(
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warm
                )
            )
            miles.append(warm)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_e - warm),
            eta_min=self.learning_rate * self.eta_min_factor,
        )
        return (
            torch.optim.lr_scheduler.SequentialLR(optimizer, scheds + [cosine], miles)
            if warm > 0
            else cosine
        )

    def train(self, net: nn.Module, masks: dict = None):
        net.train()
        for p in net.parameters():
            p.requires_grad = True
        optimizer = self._build_optimizer(net)
        scheduler = self._build_scheduler(optimizer)
        scaler = torch_amp.GradScaler(enabled=self.use_amp)

        grad_list = {}
        epoch_loss = []
        for e in range(self.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    with torch_amp.autocast():
                        log_probs = net(images)
                        loss = self.loss_func(log_probs, labels)
                    scaler.scale(loss).backward()
                    # —— 关键：保持“按 mask 截断梯度并累计 grad^2”的原始机制 ——
                    scaler.unscale_(optimizer)
                    with torch.no_grad():
                        if masks is not None:
                            for name, param in net.named_parameters():
                                if name in masks:
                                    if grad_list.get(name) is None:
                                        grad_list[name] = [None, 0]
                                    g2 = (param.grad * param.grad).to("cpu")
                                    if grad_list[name][0] is None:
                                        grad_list[name][0] = g2
                                        grad_list[name][1] = 1
                                    else:
                                        grad_list[name][0] += g2
                                        grad_list[name][1] += 1
                                    param.grad = param.grad * masks[name]
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    log_probs = net(images)
                    loss = self.loss_func(log_probs, labels)
                    loss.backward()
                    with torch.no_grad():
                        if masks is not None:
                            for name, param in net.named_parameters():
                                if name in masks:
                                    if grad_list.get(name) is None:
                                        grad_list[name] = [None, 0]
                                    g2 = (param.grad * param.grad).to("cpu")
                                    if grad_list[name][0] is None:
                                        grad_list[name][0] = g2
                                        grad_list[name][1] = 1
                                    else:
                                        grad_list[name][0] += g2
                                        grad_list[name][1] += 1
                                    param.grad = param.grad * masks[name]
                    optimizer.step()
                batch_loss.append(loss.item())
                if self.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local] LR={optimizer.param_groups[0]['lr']:.6e} Loss={loss.item():.4f}"
                    )
            scheduler.step()
            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))
        optimizer.zero_grad(set_to_none=True)
        return net.state_dict(), sum(epoch_loss) / max(1, len(epoch_loss)), grad_list


class Client:

    def __init__(
        self,
        id,
        lr,
        batch_size,
        local_ep,
        device,
        momentum,
        use_data,
        use_model,
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=False,
        verbose=False,
    ):
        self.id = id
        # self.model: torch.nn.Module = None
        # self.mask = None
        self.local_ep = local_ep
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.momentum = momentum
        self.grad_dict = None
        self.use_data, self.use_model = use_data, use_model
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)

    def train(self, train_dataset: Dataset, client_net: nn.Module, masks):
        self.mask_param(client_net, masks)
        # client_net.train()
        local = LocalUpdate(
            self.lr,
            self.batch_size,
            self.local_ep,
            self.device,
            self.momentum,
            train_dataset,
            optimizer_name=self.optimizer,
            weight_decay=self.weight_decay,
            label_smoothing=self.label_smoothing,
            warmup_local_epochs=self.warmup_local_epochs,
            eta_min_factor=self.eta_min_factor,
            use_amp=self.use_amp,
            verbose=self.verbose,
        )
        w, loss, grad_dict = local.train(copy.deepcopy(client_net), masks)
        # self.grad_dict += grad_dict
        if self.grad_dict is None:
            self.grad_dict = grad_dict
        else:
            for name, val in self.grad_dict.items():
                if val[0] is None:
                    val[0] = grad_dict[name][0]
                    val[1] = grad_dict[name][1]
                else:
                    val[0] += grad_dict[name][0]
                    val[1] += grad_dict[name][1]
        # update = copy.deepcopy(w)
        client_net_param = client_net.state_dict()
        with torch.no_grad():
            for name, param in client_net.state_dict().items():
                # update[name] -= param
                client_net_param[name] = w[name] - client_net_param[name]
        # self.model.load_state_dict(w)
        return client_net_param

    def mask_param(self, net: nn.Module, masks:dict):
        # if self.use_data in ('mnist', 'cifar10', 'cifar100', 'tiny-imagenet') and self.use_model == 'mlp':
        #     model_param = net.state_dict()
        #     model_param['layer_hidden.weight'] = model_param['layer_hidden.weight'] * masks
        #     net.load_state_dict(model_param)
        # else:
        #     raise Exception("无法识别use_data或者use_model")
        net_param = net.state_dict()
        for name, param in net_param.items():
            if name in masks.keys():
                net_param[name] *= masks[name]
        net.load_state_dict(net_param)

    def get_local_z(self):
        local_z_dict = {}
        for name in self.grad_dict.keys():
            local_z_dict[name] = self.grad_dict[name][0] / self.grad_dict[name][1]
            # for i in range(1, len(self.grad_dict)):
            #     local_z_dict[name] += self.grad_dict[name][i]
            # local_z_dict[name] /= len(self.grad_dict[name])
            self.grad_dict[name].clear()
            self.grad_dict[name] = [None, 0]
        return local_z_dict


class PrunFed:

    def __init__(
        self,
        client_num,  # 客户端数量
        lr,  # 客户端端本地训练的学习率
        batch_size,  # 客户端本地训练的batch_size
        local_ep,  # 客户端本地迭代次数
        device,  # 使用什么设备训练
        momentum,  # 优化函数的参数
        use_model,  # 使用什么模型
        use_data,  # 使用什么数据集
        K,  # 全局训练次数
        c,  # 总时间系数
        ts,  # 每个神经元参数的时间系数, torch.tensor([n, m])
        client_cmp,
        glob_model: nn.Module,
        stop_time=1000,
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,
        verbose=False,
    ):
        self.client_num = client_num
        self.lr = lr
        self.local_ep = local_ep
        self.device = device
        self.batch_size = batch_size
        self.momentum = momentum
        # self.glob_model = self.create_model(use_model, use_data)
        self.glob_model = glob_model
        self.masks = self.create_mask(use_model, use_data)
        self.use_data, self.use_model = use_data, use_model
        self.K = K
        self.clients = [Client(id, self.lr, self.batch_size, self.local_ep, self.device, self.momentum, self.use_data, self.use_model) for id in
                   range(self.client_num)]
        self.c = c
        self.ts = ts
        self.use_model = use_model
        self.use_data = use_data
        self.client_cmp = client_cmp
        self.client_cmp_arr = gen_client_cmp(client_num, heterogeneous_strategy_dict[client_cmp])
        self.server_time = 0
        self.stop_time = stop_time
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)

    # def create_model(self, use_model: str, use_data: str):
    #     """
    #     初始化模型
    #     @param use_model:
    #     @param use_data:
    #     @return:
    #     """
    #     if use_model == 'mlp' and use_data == 'mnist':
    #         net_glob = MLP(dim_in=28 * 28, dim_hidden=200, dim_out=10).to(self.device)
    #         return net_glob
    #     else:
    #         raise Exception("use_model或者use_data指定错误")

    def create_mask(self, use_model: str, use_data: str):
        """
        创建初始化mask
        @param use_model:
        @param use_data:
        @return:
        """
        masks = {}
        # if use_model == 'mlp' and use_data in ('mnist', 'cifar10', 'cifar100', 'tiny-imagenet'):
        # return torch.ones_like(self.glob_model.state_dict()['layer_hidden.weight']).to(self.device)
        for name, param in self.glob_model.state_dict().items():
            if name.endswith('.weight'):
                masks[name] = (torch.ones_like(self.glob_model.state_dict()[name]).to(self.device))
        return masks
        # else:
        #     raise Exception("use_model或者use_data指定错误")

    def train(self, train_datasets, test_dataset, log, data_file=None, lr_update_strategy=None):

        """
        @param train_datasets:
        @param test_dataset:
        @return:
        """
        # ===================初始化变量===================
        self.server_time = 0
        data_sum_num = 0
        self.glob_model.to(self.device)
        weights = []
        for train_dataset in train_datasets:
            data_sum_num += len(train_dataset)
            weights.append(len(train_dataset))
        for i in range(len(weights)):
            weights[i] /= data_sum_num

        # for client in self.clients:
        # client.model = copy.deepcopy(self.glob_model)
        # client.mask = copy.deepcopy(self.mask)
        # ================================================

        """
        ========================== 存储过程数据========================
        """

        dic = {
            # 'server': [],  # （时间，精度，损失）
            'client_num': self.client_num,
            'lr': self.lr,
            'momentum': self.momentum,
            'use_model': self.use_model,
            'use_data': self.use_data,
            'c': self.c,
            'client_cmp': self.client_cmp
        }
        if data_file is not None:
            save_file_to_json(dic, data_file)

        """
        ***************************************************************
        """

        for k in range(self.K):
            lr = lr_update_strategy(k) if lr_update_strategy else self.lr
            updates = []
            longest_time = 0
            for client in self.clients:
                client.lr = lr
                start_time = time.time()
                update = client.train(train_datasets[client.id], copy.deepcopy(self.glob_model), self.masks)
                train_time = time.time() - start_time
                real_train_time = self.get_real_train_time(train_time, client)
                longest_time = max(real_train_time, longest_time)
                updates.append(update)
            self.aggregate(updates, weights)
            if self.is_reconfig(k):
                # self.log.print("------------------ 开始聚合 -------------------")
                z = self.get_z(weights)
                mask_new = self.algorithm2(z)
                self.masks = mask_new
                # self.glob_model.load_state_dict(w_new)
                # self.log.print(mask_new)
                # self.log.print("------------------ 聚合结束 -------------------")
            # for client in self.clients:
            #     client.model.load_state_dict(self.glob_model.state_dict())
            #     client.mask = self.mask
            self.server_time += longest_time
            acc, loss = test_img(self.glob_model, test_dataset, self.batch_size, self.device)
            # dic['server'].append((self.server_time, float(acc), float(loss)))
            if data_file is not None:
                save_file_to_json({'epoch': k,
                               'server_time': self.server_time,
                               'acc': float(acc),
                               'loss': float(loss)}, data_file)
            log.print(f"epoch : {k}, server_time: {self.server_time}, acc: {acc}, loss: {loss}")
            if self.stop_time < self.server_time:
                break
        return dic

    def aggregate(self, updates, weights):
        for weight, update in zip(weights, updates):
            with torch.no_grad():
                server_param = self.glob_model.state_dict()
                for name, param in server_param.items():
                    server_param[name] += weight * update[name]
                self.glob_model.load_state_dict(server_param)

    def is_reconfig(self, k):
        if k % 3 == 0:
            return True
        return False

    def get_z(self, weights):
        """
        获得新的z
        @return:
        """
        glob_z_dict = self.clients[0].get_local_z()
        for name in glob_z_dict.keys():
            glob_z_dict[name] *= weights[0]
        for i in range(1, len(self.clients)):
            # glob_z_dict += self.clients[i].get_local_z() * weights[i]
            d = self.clients[i].get_local_z()
            for name in glob_z_dict.keys():
                glob_z_dict[name] += d[name] * weights[i]
        return glob_z_dict

    def algorithm2(self, z:dict):
        """
        算法2
        @param z:
        @return: w_new, mask_new
        """
        masks_new = {}
        for name in z.keys():
            z[name] = z[name].to(self.device)
            mask_z = z[name] * self.masks[name]
            delta_M = torch.sum(mask_z)
            delta_T = self.c + torch.sum(self.ts[name])
            threshold = delta_M / delta_T
            mask_new = (z[name] / self.ts[name]) > threshold
            w_new = self.glob_model.state_dict()
            w_new[name] *= mask_new
            self.glob_model.load_state_dict(w_new)
            masks_new[name] = mask_new
        return masks_new

    def get_real_train_time(self, train_time, client):
        return train_time / self.client_cmp_arr[client.id]


if __name__ == "__main__":
    
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'non-iid':
        iid = False
        alpha = 0.5
        log_file = "FedPrun-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "FedPrun-iid.log"
    

    model_name = 'resnet'
    data_name = 'tinyimagenet'
    client_cmp = 3
    global_net = get_model(data_name, model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ts = {}
    for name, param in global_net.state_dict().items():
        if name.endswith(".weight"):
            ts[name] = torch.ones_like(param).to(device)
    fed_data = FederatedDataset(data_name, 4, ratios=[0.25]*4, is_iid=iid, alpha=alpha)
    prun_fed = PrunFed(
        client_num=4,
        lr=0.0005,
        batch_size=128,
        local_ep=5,
        device=device,
        momentum=0.5,
        use_model=model_name,
        use_data=data_name,
        K=1000,
        c=1,
        ts=ts,
        client_cmp=client_cmp,
        glob_model=global_net,
        stop_time=500
    )
    
    prun_fed.train(
        train_datasets=fed_data.train_datas,
        test_dataset=fed_data.test_dataset,
        log=MyLog(log_file)
    )
