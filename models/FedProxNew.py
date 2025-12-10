import argparse
import copy
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from models.test import test_img
from utils.tool import save_file_to_json
from torch.cuda import amp as torch_amp  # NEW
import torch.nn as nn  # 如果未显式导入过


class ClientConfig:
    def __init__(self, batch_size, lr, momentum, local_ep, device, mu, client_cmp,
                 optimizer="adamw", weight_decay=0.05, label_smoothing=0.1,
                 warmup_local_epochs=1, eta_min_factor=0.1, use_amp=None, verbose=False):
        self.local_ep = local_ep
        self.device = device
        self.batch_size = batch_size
        self.lr = lr
        self.momentum = momentum
        self.mu = mu
        self.client_cmp = client_cmp
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)


class Client:
    def __init__(self, model, client_config, train_dataset):
        self.model = model
        self.client_config = client_config
        self.data_loader = DataLoader(
            train_dataset, batch_size=client_config.batch_size, shuffle=True
        )
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=self.client_config.label_smoothing
        )

    def _build_optimizer(self):
        params = self.model.parameters()
        if self.client_config.optimizer == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.client_config.lr,
                weight_decay=self.client_config.weight_decay,
                betas=(0.9, 0.999),
            )
        elif self.client_config.optimizer == "adam":
            return torch.optim.Adam(
                params,
                lr=self.client_config.lr,
                weight_decay=self.client_config.weight_decay,
                betas=(0.9, 0.999),
            )
        else:
            return torch.optim.SGD(
                params,
                lr=self.client_config.lr,
                momentum=0.9,
                weight_decay=self.client_config.weight_decay,
            )

    def _build_scheduler(self, optimizer):
        total_e = self.client_config.local_ep
        warm = max(0, min(self.client_config.warmup_local_epochs, total_e))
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
            eta_min=self.client_config.lr * self.client_config.eta_min_factor,
        )
        return (
            torch.optim.lr_scheduler.SequentialLR(optimizer, scheds + [cosine], miles)
            if warm > 0
            else cosine
        )

    def train(self, glob_net: nn.Module):
        self.model.train()
        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer)
        scaler = torch_amp.GradScaler(enabled=self.client_config.use_amp)

        for epoch in range(self.client_config.local_ep):
            for images, labels in self.data_loader:
                images, labels = images.to(self.client_config.device), labels.to(
                    self.client_config.device
                )
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    with torch_amp.autocast():
                        pred = self.model(images)
                        prox = 0.0
                        for w, w_t in zip(
                            self.model.parameters(), glob_net.parameters()
                        ):
                            prox += (w - w_t).norm(2)  # 保持你的近端项写法
                        loss = (
                            self.criterion(pred, labels)
                            + (self.client_config.mu / 2.0) * prox
                        )
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    pred = self.model(images)
                    prox = 0.0
                    for w, w_t in zip(self.model.parameters(), glob_net.parameters()):
                        prox += (w - w_t).norm(2)
                    loss = (
                        self.criterion(pred, labels)
                        + (self.client_config.mu / 2.0) * prox
                    )
                    loss.backward()
                    optimizer.step()
            scheduler.step()
        return self.model


class FedProxNew:
    def __init__(self,
                 glob_net: torch.nn.Module,
                 client_num,
                 C,
                 device,
                 client_config,
                 client_cmp,
                 stop_time):
        self.glob_net = glob_net.to(device)
        self.C = C
        self.client_num = client_num
        self.device = device
        self.client_config: ClientConfig = client_config
        self.client_cmp = client_cmp
        self.stop_time = stop_time
        # print(client_cmp)

    def train(self, train_datasets, test_dataset, epoches, my_log, data_file=None, lr_update_strategy=None):

        self.glob_net.train()
        user_dataset_num = []
        for i in range(len(train_datasets)):
            user_dataset_num.append(len(train_datasets[i]))
        dataset_num = sum(user_dataset_num)
        server_time = 0

        dic = {
            'client_num': self.client_num,
            'prob': self.C,
            'epoches': epoches,
            'lr': self.client_config.lr,
            'momentum': self.client_config.momentum,
            'mu': self.client_config.mu,
            'client_cmp': self.client_config.client_cmp,
        }

        if data_file is not None:
            save_file_to_json(dic, data_file)

        for epoch in range(epoches):
            m = np.max([int(self.C * self.client_num), 1])
            index = random.sample(range(0, self.client_num), m)
            update = None
            longest_time = 0
            lr = lr_update_strategy(epoch) if lr_update_strategy else self.client_config.lr
            for client_idx in index:
                client_model = copy.deepcopy(self.glob_net).to(self.device)
                start = time.time()
                self.client_config.lr = lr
                client_model = Client(client_model, self.client_config, train_datasets[client_idx]).train(self.glob_net)
                train_time = time.time() - start
                real_train_time = self.get_real_train_time(train_time, client_idx)
                longest_time = max(longest_time, real_train_time)
                local_update_param = client_model.state_dict()
                weight = user_dataset_num[client_idx] / dataset_num
                with torch.no_grad():
                    for name, param in local_update_param.items():
                        local_update_param[name] = local_update_param[name] - self.glob_net.state_dict()[name]
                        local_update_param[name] *= weight
                if update is None:
                    update = local_update_param
                else:
                    for name, param in update.items():
                        update[name] += local_update_param[name]
            # 聚合
            server_param = self.glob_net.state_dict()
            for name, param in server_param.items():
                server_param[name] += update[name]
            self.glob_net.load_state_dict(server_param)

            server_time += longest_time

            acc, loss = test_img(self.glob_net, test_dataset, self.client_config.batch_size, self.device)

            # dic['server'].append((server_time, float(acc), float(loss)))
            if data_file is not None:
                save_file_to_json({'epoch': epoch,
                               'server_time': server_time,
                               'acc': float(acc),
                               'loss': float(loss)}, data_file)
            my_log.print(f"epoch: {epoch}, server_time: {server_time}, acc: {float(acc)}, loss: {float(loss)}")
            if server_time > self.stop_time:
                my_log.print(f"stop iter, epoch: {epoch}, server_time: {server_time}")
                break
        return dic

    def get_real_train_time(self, train_time, client_idx):
        return train_time / self.client_cmp[client_idx]


if __name__ == "__main__":
    from models.Model import get_model
    from models.FederatedData import FederatedDataset
    from utils.tool import MyLog, heterogeneous_strategy_dict
    from models.MyRamFed import gen_client_cmp
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "non-iid":
        iid = False
        alpha = 0.5
        log_file = "FedProx-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "FedProx-iid.log"

    use_model = 'resnet'
    use_data = 'tinyimagenet'
    client_num = 4
    client_cmp = 3

    glob_model = get_model(use_data, use_model)
    fed_data = FederatedDataset(use_data, client_num, ratios=[0.25] * client_num, is_iid=iid, alpha=alpha)
    C = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    client_config = ClientConfig(
        batch_size=32,
        lr=0.0005,
        momentum=0.5,
        local_ep=5,
        device=device,
        mu=0.01,
        client_cmp=client_cmp
    )

    client_cmp_array = gen_client_cmp(
        client_num, heterogeneous_strategy_dict[client_cmp]
    )

    fed_prox = FedProxNew(glob_model, 
                          client_num, 
                          C, 
                          device, 
                          client_config, 
                          client_cmp_array, 
                          stop_time=500)

    fed_prox.train(fed_data.train_datas, 
                   fed_data.test_dataset, 
                   1000, 
                   MyLog(log_file))
