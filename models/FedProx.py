"""
基本流程：
1. 服务器生成全局模型
2. 客户端以概率k选择是否参与训练
3. 参与训练的客户端训练Omega-inexact minimizer
4. 把更新返回给服务器，服务器等待所有客户端更新
5. 继续开启下一轮训练
"""
import copy
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.Nets import MLP, CNNMnist, CNNCifar
from models.test import test_img
from torch.optim import Optimizer
import numpy as np
from utils.tool import MyLog, heterogeneous_strategy_dict
from models.MyRamFed import gen_client_cmp


class PerturbedGradientDescent(Optimizer):
    def __init__(self, params, lr=0.01, mu=0.0):
        default = dict(lr=lr, mu=mu)
        super().__init__(params, default)

    @torch.no_grad()
    def step(self, global_params, device):
        for group in self.param_groups:
            for p, g in zip(group['params'], global_params):
                g = g.to(device)
                d_p = p.grad.data + group['mu'] * (p.data - g.data)
                p.data.add_(d_p, alpha=-group['lr'])


class LocalUpdate:
    def __init__(self, optimizer: PerturbedGradientDescent, batch_size, local_ep, device, dataset, glob_model):
        self.local_ep = local_ep
        self.loss_func = nn.CrossEntropyLoss()
        self.selected_clients = []
        self.device = device
        self.ldr_train = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.optimizer = optimizer
        self.glob_model = glob_model

    def train(self, net: nn.Module):
        net.train()
        # net.to(self.device)
        for name, param in net.named_parameters():
            param.requires_grad = True
        # optimizer = torch.optim.SGD(net.parameters(), lr=self.learning_rate, momentum=self.momentum)
        epoch_loss = []
        for iter in range(self.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                log_probs = net(images)
                loss = self.loss_func(log_probs, labels)
                loss.backward()
                self.optimizer.step(self.glob_model.parameters(), self.device)
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)


class ClientConfig:
    def __init__(self, client_num, lr, batch_size, local_ep, device, momentum, mu, gamma, client_cmp, learning_rate_decay, is_slow_threshold):
        self.lr = lr
        self.batch_size = batch_size
        self.local_ep = local_ep
        self.device = device
        self.momentum = momentum
        self.mu = mu
        self.gamma = gamma
        self.client_cmp = client_cmp
        self.client_cmp_arr = gen_client_cmp(client_num, heterogeneous_strategy_dict[client_cmp])
        self.is_slow = np.array(self.client_cmp_arr) <= is_slow_threshold
        self.is_slow_threshold = is_slow_threshold
        self.learning_rate_decay = learning_rate_decay


class Client:
    def __init__(self,
                 id,
                 # glob_model,
                 lr,
                 batch_size,
                 local_ep, device, momentum, mu, gamma,
                 is_slow,
                 learning_rate_decay):
        self.id = id
        # self.model: torch.nn.Module = copy.deepcopy(glob_model)
        # self.update_model(glob_model)
        self.local_ep = local_ep
        self.device = device
        self.lr = lr
        self.batch_size = batch_size
        self.momentum = momentum
        self.mu = mu
        self.gamma = gamma
        self.loss = nn.CrossEntropyLoss()
        self.is_slow = is_slow
        self.learning_rate_decay = learning_rate_decay

    def train(self, train_dataset: Dataset, model: nn.Module):
        # glob_param = copy.deepcopy(self.model.parameters())
        # self.model.to(self.device)
        glob_model = copy.deepcopy(model)
        max_local_ep = self.local_ep
        optimizer = PerturbedGradientDescent(model.parameters(), lr=self.lr, mu=self.mu)
        learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=optimizer,
            gamma=self.gamma
        )
        if self.is_slow:
            max_local_ep = np.random.randint(1, self.local_ep // 2)
        local = LocalUpdate(optimizer, self.batch_size, max_local_ep, self.device, train_dataset, glob_model)
        w, loss = local.train(model)

        if self.learning_rate_decay:
            learning_rate_scheduler.step()

        # update = copy.deepcopy(w)
        glob_model_param = glob_model.state_dict()
        with torch.no_grad():
            for name, param in w.items():
                glob_model_param[name] = w[name] - glob_model_param[name]
        # self.model.load_state_dict(w)
        return glob_model_param

    # def update_model(self, glob_model):
    #     self.model.load_state_dict(glob_model.state_dict())


class FedProx:
    def __init__(self,
                 client_num: int,
                 T: int,
                 probability,
                 use_data: str,
                 use_model: str,
                 client_config: ClientConfig,
                 glob_model: nn.Module):
        self.client_num = client_num
        self.T = T
        self.probability = probability
        self.glob_model = glob_model
        self.client_config = client_config
        self.clients = self.create_client(client_num)
        self.use_model = use_model
        self.use_data = use_data
        self.server_time = 0

    # def broadcast_glob_model(self):
    #     for client in self.clients:
    #         client.model.load_state_dict(self.glob_model.state_dict())

    def create_client(self, client_num):
        return [Client(id, self.client_config.lr, self.client_config.batch_size, self.client_config.local_ep,
                       self.client_config.device, self.client_config.momentum, self.client_config.mu,
                       self.client_config.gamma, self.client_config.is_slow[id],
                       self.client_config.learning_rate_decay[id]) for id in range(client_num)]

    # def create_model(self, use_data: str, use_model: str):
    #     if use_data == 'mnist' and use_model == 'mlp':
    #         return MLP(dim_in=28 * 28, dim_hidden=200, dim_out=10)
    #     else:
    #         raise Exception("无法识别use_data或者use_model")

    def select_client(self, clients, prob):
        """
        客户端根据概率选择是否参与这次训练
        @param clients:
        @param prob:
        @return:
        """
        res = []
        for i in range(len(clients)):
            if np.random.rand() < prob[i]:
                res.append(i)
        return res

    def train(self, train_datasets, test_dataset, log):
        """
        @param train_datasets:
        @param test_dataset:
        @return:
        """

        # ========================准备数据========================
        self.server_time = 0
        self.glob_model.to(self.client_config.device)
        data_sum_num = 0
        for train_dataset in train_datasets:
            data_sum_num += len(train_dataset)
        # ========================================================

        """
        ========================= 需要记录的数据 ===========================
        """
        dic = {
            'server': [],  # 记录（时间，精度，损失）
            'client_num': self.client_num,
            'use_model': self.use_model,
            'use_data': self.use_data,
            'prob': self.probability,
            'T': self.T,
            'lr': self.client_config.lr,
            'momentum': self.client_config.momentum,
            'mu': self.client_config.mu,
            'gamma': self.client_config.gamma,
            'is_slow_threshold': self.client_config.is_slow_threshold,
            'client_cmp': self.client_config.client_cmp,
            'learning_rate_decay': self.client_config.learning_rate_decay
        }
        """
        ********************************************************************
        """

        for t in range(self.T):
            # self.broadcast_glob_model()
            selected_client_id = self.select_client(self.clients, self.probability)
            updates = []
            weights = []
            longest_time = 0
            glob_update = None
            for client_id in selected_client_id:
                client = self.clients[client_id]
                start_time = time.time()
                update = client.train(train_datasets[client.id], copy.deepcopy(self.glob_model))
                train_time = time.time() - start_time
                # 计算real_train_time
                real_train_time = self.get_real_train_time(train_time, client)
                longest_time = max(real_train_time, longest_time)
                weight = len(train_datasets[client.id]) / data_sum_num
                # updates.append(update)
                # weights.append(len(train_datasets[client.id]) / data_sum_num)
                if glob_update is None:
                    glob_update = update
                    with torch.no_grad():
                        for name, param in glob_update.items():
                            glob_update[name] = weight * glob_update[name]
                else:
                    # glob_update += weight * update
                    with torch.no_grad():
                        for name, param in glob_update.items():
                            glob_update[name] += weight * update[name]

            # self.aggregation(updates, weights)
            with torch.no_grad():
                glob_model_param = self.glob_model.state_dict()
                for name, param in glob_model_param.items():
                    glob_model_param[name] += glob_model_param[name]
            self.server_time += longest_time
            acc, loss = test_img(self.glob_model, test_dataset, self.client_config.batch_size,
                                 self.client_config.device)

            dic['server'].append((self.server_time, float(acc), float(loss)))

            log.print(f"epoch: {t}, server_time: {self.server_time}, acc: {acc}, loss: {loss}")

        return dic

    def aggregation(self, updates, weights):
        for weight, update in zip(weights, updates):
            with torch.no_grad():
                server_param = self.glob_model.state_dict()
                for name, param in server_param.items():
                    server_param[name] += weight * update[name]
                self.glob_model.load_state_dict(server_param)

    def get_real_train_time(self, train_time, client):
        return train_time / self.client_config.client_cmp_arr[client.id]
