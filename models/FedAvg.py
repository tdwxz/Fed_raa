import time
import torch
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


class FedAvg:
    def __init__(self, 
                 client_num, 
                 use_model, 
                 use_data, 
                 train_datasets, 
                 test_dataset,
                 client_config: ClientConfig, 
                 glob_model: nn.Module, 
                 stop_time=1000):
        self.client_num = client_num
        self.client_config = client_config
        self.glob_model = glob_model
        self.server_time = 0
        self.train_datasets = train_datasets
        self.train_data_num = 0
        for train_dataset in train_datasets:
            self.train_data_num += len(train_dataset)
        self.test_dataset = test_dataset
        self.use_data = use_data
        self.use_model = use_model
        self.stop_time = stop_time
        
    def train(self, epochs, log: MyLog, data_file, lr_update_strategy=None):
        self.glob_model.train()
        self.glob_model.to(self.client_config.device)
        self.server_time = 0
        clients = [LocalUpdate(self.client_config.lr, self.client_config.batch_size, self.client_config.local_ep,
                       self.client_config.device, self.client_config.momentum, self.train_datasets[id],
                       optimizer_name=self.client_config.optimizer,
                       weight_decay=self.client_config.weight_decay,
                       label_smoothing=self.client_config.label_smoothing,
                       warmup_local_epochs=self.client_config.warmup_local_epochs,
                       eta_min_factor=self.client_config.eta_min_factor,
                       use_amp=self.client_config.use_amp,
                       verbose=self.client_config.verbose)
           for id in range(self.client_num)]

        dic = {
            "client_num": self.client_num,
            "use_data": self.use_data,
            "use_model": self.use_model,
            "lr": self.client_config.lr,
            "momentum": self.client_config.momentum,
            "client_cmp": self.client_config.client_cmp
        }
        if data_file is not None:
            save_file_to_json(dic, data_file)
        for epoch in range(epochs):
            longest_time = 0
            updates = []
            lr = lr_update_strategy(epoch) if lr_update_strategy else self.client_config.lr
            for idx in range(self.client_num):
                client = clients[idx]
                client.learning_rate = lr
                start = time.time()
                w, loss = client.train(copy.deepcopy(self.glob_model).to(self.client_config.device))
                longest_time = max(self.get_real_train_time(time.time() - start, idx), longest_time)
                with torch.no_grad():
                    for name, param in self.glob_model.state_dict().items():
                        w[name] -= param
                updates.append((idx, w))
            while len(updates) > 0:
                update = updates.pop()
                self.aggregate(update[1], update[0])
            self.server_time += longest_time
            acc, loss = test_img(self.glob_model, self.test_dataset, self.client_config.batch_size,
                                 self.client_config.device)
            if data_file is not None:
                save_file_to_json({'acc': float(acc), 'loss': float(loss), 'server_time': self.server_time, 'epoch': epoch}, data_file)
            log.print(f'epoch: {epoch}, server_time: {self.server_time}, acc: {acc}, loss: {loss}')
            if self.server_time > self.stop_time:
                log.print(f"stop iter, epoch: {epoch}, server_time: {self.server_time}")
                break
        return dic

    def aggregate(self, update, idx):
        data_proportion = len(self.train_datasets[idx]) / self.train_data_num
        with torch.no_grad():
            server_param = self.glob_model.state_dict()
            for name, param in server_param.items():
                server_param[name] += data_proportion * update[name]
            self.glob_model.load_state_dict(server_param)

    def get_real_train_time(self, train_time, idx):
        return train_time / self.client_config.client_cmp_arr[idx]


if __name__ == "__main__":

    from models.Model import get_model
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "non-iid":
        iid = False
        alpha = 0.5
        log_file = "FedAvg-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "FedAvg-iid.log"

    client_num = 4
    lr = 0.0005
    batch_size = 128
    client_cmp = 3
    local_ep = 5
    momentum = 0.5
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    use_data = 'tinyimagenet'
    use_model = 'resnet'

    epochs = 50
    data_file = None

    client_config = ClientConfig(client_num, lr, batch_size,
                             client_cmp,
                             local_ep, momentum, device)
    data = FederatedDataset(use_data, client_num, ratios=[0.25] * client_num, is_iid=iid, alpha=alpha)

    glob_model = get_model(use_data, use_model)

    fed_avg = FedAvg(client_num, use_model, use_data, data.train_datas, data.test_dataset, client_config, glob_model, stop_time=500)
    train_data = fed_avg.train(epochs, MyLog(log_file), data_file)
