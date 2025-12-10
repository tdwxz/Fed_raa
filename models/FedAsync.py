import time

import torch
from models.Client import Clients, Client
from models.Nets import MLP, CNNMnist, CNNCifar
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import copy
from utils.tool import MyLog, heterogeneous_strategy_dict, save_file_to_json
from models.test import test_img
from models.MyRamFed import gen_client_cmp
from models.FederatedData import FederatedDataset
from torch.cuda import amp as torch_amp  # NEW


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

    def train(self, net: nn.Module):
        net.train()
        for p in net.parameters():
            p.requires_grad = True
        optimizer = self._build_optimizer(net)
        scheduler = self._build_scheduler(optimizer)
        scaler = torch_amp.GradScaler(enabled=self.use_amp)

        epoch_loss = []
        for e in range(self.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    with torch_amp.autocast():
                        logits = net(images)
                        loss = self.loss_func(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = net(images)
                    loss = self.loss_func(logits, labels)
                    loss.backward()
                    optimizer.step()
                batch_loss.append(loss.item())
                if self.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local] LR={optimizer.param_groups[0]['lr']:.6e} Loss={loss.item():.4f}"
                    )
            scheduler.step()
            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))
        optimizer.zero_grad(set_to_none=True)
        return net.state_dict(), sum(epoch_loss) / max(1, len(epoch_loss))


class UpdateModel:
    def __init__(self):
        self.w = None
        self.loss = None
        self.new_update = None
        self.update_time = 0
        self.train_client_id = 0
        self.start_train_time = 0

    def __lt__(self, other):
        if isinstance(other, UpdateModel):
            return self.update_time > other.update_time
        return NotImplemented


class ClientConfig:
    def __init__(
        self,
        client_num,
        lr,
        batch_size,
        client_cmp,
        local_ep,
        momentum,
        device,
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,
        verbose=False,
    ):
        self.lr = lr
        self.batch_size = batch_size
        self.client_cmp = client_cmp
        self.local_ep = local_ep
        self.momentum = momentum
        self.device = device
        self.client_cmp_arr = gen_client_cmp(client_num, heterogeneous_strategy_dict[client_cmp])
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)


class FedAsync:
    def __init__(self, client_num, use_model, use_data, train_datasets, test_dataset,
                 client_config: ClientConfig, glob_model: nn.Module, stop_time=1000):
        self.client_num = client_num
        self.clients = Clients(client_num)
        self.client_config = client_config
        self.glob_model = glob_model
        self.server_time = 0
        self.train_datasets = train_datasets
        # ------------------- 统计数据总量----------------------
        self.train_data_num = 0
        for train_dataset in train_datasets:
            self.train_data_num += len(train_dataset)
        # ******************************************************
        self.test_dataset = test_dataset
        self.use_data = use_data
        self.use_model = use_model
        self.stop_time = stop_time

    # def create_model(self, use_model, use_data):
    #     if use_model == 'mlp' and use_data == 'mnist':
    #         return MLP(28 * 28, 200, 10)
    #     else:
    #         raise Exception("未识别use_model或者use_data")

    def train(self, epochs, my_log: MyLog, data_file, lr_update_strategy=None):
        """
        训练函数
        @param epochs:
        @return:
        """
        """
        ========================初始化=======================
        """
        self.glob_model.train()
        self.glob_model.to(self.client_config.device)
        self.server_time = 0
        self.clients.set_client_initial_time(self.server_time)
        # client_train_time = self.client_config.client_cmp
        """
        ******************************************************
        """

        """
        =======================需要记录的数据==================
        """
        dic = {
            "client_num": self.client_num,
            "use_data": self.use_data,
            "use_model": self.use_model,
            "lr": self.client_config.lr,
            "momentum": self.client_config.momentum,
            "client_cmp": self.client_config.client_cmp
        }
        """
        ********************************************************
        """
        if data_file is not None:
            save_file_to_json(dic, data_file)
        """
        =========================开始训练=======================
        """
        client_train_num = [0 for _ in range(self.client_num)]
        for epoch in range(epochs):

            while self.clients.relax_list[-1].current_time <= self.server_time:
                client: Client = self.clients.relax_list.pop()
                lr = (
                    lr_update_strategy(client_train_num[client.client_id])
                    if lr_update_strategy
                    else self.client_config.lr
                )
                client_train_num[client.client_id] += 1
                client.current_time = self.server_time
                local = LocalUpdate(lr, self.client_config.batch_size, self.client_config.local_ep,
                    self.client_config.device, self.client_config.momentum,
                    self.train_datasets[client.client_id],
                    optimizer_name=self.client_config.optimizer,
                    weight_decay=self.client_config.weight_decay,
                    label_smoothing=self.client_config.label_smoothing,
                    warmup_local_epochs=self.client_config.warmup_local_epochs,
                    eta_min_factor=self.client_config.eta_min_factor,
                    use_amp=self.client_config.use_amp,
                    verbose=self.client_config.verbose)

                start_time = time.time()
                w, loss = local.train(copy.deepcopy(self.glob_model).to(self.client_config.device))

                train_time = time.time() - start_time
                real_train_time = self.get_real_train_time(train_time, client)

                update_model = UpdateModel()
                update_model.start_train_time = client.current_time
                client.current_time = client.current_time + real_train_time
                update_model.train_client_id = client.client_id
                update_model.w, update_model.loss, update_model.update_time = copy.deepcopy(w), loss, client.current_time

                # 记录客户端训练数据
                # dic['client'].append((client.client_id, client.current_time, float(loss)))

                with torch.no_grad():
                    for name, param in self.glob_model.state_dict().items():
                        # param = param.to(self.client_config.device)
                        w[name] -= param
                    update_model.new_update = w

                self.clients.update_list.add(update_model)
                self.clients.relax_list.add(client)
            lately_update = self.clients.update_list.pop()
            self.aggregate(lately_update)
            acc, loss = test_img(self.glob_model,
                                 self.test_dataset, self.client_config.batch_size, self.client_config.device)

            # 更新服务器时间
            self.server_time = lately_update.update_time

            # 记录服务端数据
            # dic['server'].append((self.server_time, float(acc), float(loss)))
            if data_file is not None:
                save_file_to_json({'acc': float(acc), 'loss': float(loss), 'server_time': self.server_time, 'epoch': epoch}, data_file)
            my_log.print(f"epoch: {epoch}, server_time: {self.server_time}, acc: {acc}, loss: {loss}")
            if self.server_time > self.stop_time:
                my_log.print(f"stop iter, epoch: {epoch}, server_time: {self.server_time}")
                break
        """
        ***********************************************************
        """
        return dic

    def aggregate(self, update: UpdateModel):
        # self.log.print(f"begin aggregate neuron_idx: {update.target_neuron_idx}, client_id: {update.train_client_id}")
        update_param = update.new_update

        # 根据模型聚合参数
        staleness = self.get_staleness(update)  # 陈旧性
        data_proportion = len(self.train_datasets[update.train_client_id]) / self.train_data_num

        # self.log.print(
        #     f"FedAsync.aggregate:: client_id: {update.train_client_id}, staleness: {staleness}")

        with torch.no_grad():
            server_param = self.glob_model.state_dict()
            for name, param in server_param.items():
                # param = update_param[name].to(self.client_config.device)
                server_param[name] += data_proportion * staleness * update_param[name]
            self.glob_model.load_state_dict(server_param)

    def get_staleness(self, update: UpdateModel):
        return 1 / (update.update_time / 100 - update.start_train_time / 100 + 1)

    def get_real_train_time(self, train_time, client):
        return train_time / self.client_config.client_cmp_arr[client.client_id]


if __name__ == "__main__":

    from models.Model import get_model
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'non-iid':
        iid = False
        alpha = 0.5
        log_file = "FedAsync-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "FedAsync-iid.log"
    

    client_num = 4
    lr = 0.0005
    batch_size = 128
    client_cmp = 3
    local_ep = 5
    momentum = 0.5
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_data = 'tinyimagenet'
    use_model = 'resnet'
    

    client_config = ClientConfig(
        client_num, lr, batch_size, client_cmp, local_ep, momentum, device
    )
    data = FederatedDataset(use_data, client_num, is_iid=iid, alpha=alpha, ratios=[0.25] * client_num)
    # my_log = MyLog(log_file)
    epochs = 3000
    data_file = None

    glob_net = get_model(use_data, use_model)
    fed_async = FedAsync(
        client_num,
        use_model,
        use_data,
        data.train_datas,
        data.test_dataset,
        client_config,
        glob_net,
        stop_time=500,
    )
    train_data = fed_async.train(epochs, MyLog(log_file), data_file)
