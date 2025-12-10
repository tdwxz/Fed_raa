import copy
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from utils.tool import MyLog, heterogeneous_strategy_dict, save_file_to_json
from models.MyRamFed import gen_client_cmp
from models.Model import ClientSide, ServerSide
from torch.cuda import amp as torch_amp


def train_server(fx_client,
                 y,
                 net_glob_server,
                 device,
                 lr,
                 criterion,
                 momentum,
                 server_optimizer):
    net_glob_server.train()
    server_optimizer.zero_grad()
    fx_client, y = fx_client.to(device), y.to(device)
    fx_server = net_glob_server(fx_client)
    loss = criterion(fx_server, y)
    loss.backward()
    dfx_client = fx_client.grad.clone().detach()
    server_optimizer.step()
    return dfx_client


# 推理时不需要梯度，做个无梯度加速
def forward_server(fx_client, net_glob_server, device):
    net_glob_server.eval()
    with torch.no_grad():
        fx_client = fx_client.to(device)
        fx_server = net_glob_server(fx_client)
    return fx_server


def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg


class Client:

    def __init__(
        self,
        idx,
        lr,
        device,
        dataset_train,
        dataset_test,
        batch_size,
        optimizer_name="adamw",
        weight_decay=0.05,  # NEW
        label_smoothing=0.1,  # NEW
        local_ep=5,  # NEW: 不再硬编码，外部可配
        warmup_local_epochs=1,  # NEW
        eta_min_factor=0.1,  # NEW
        use_amp=False,  # NEW
        verbose=False,  # NEW
    ):
        self.idx = idx
        self.lr = float(lr)
        self.device = device
        self.local_ep = int(local_ep)
        self.optimizer_name = optimizer_name.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)

        if dataset_train:
            self.ldr_train = DataLoader(
                dataset_train, batch_size=batch_size, shuffle=True
            )
        if dataset_test:
            self.ldr_test = DataLoader(
                dataset_test, batch_size=batch_size, shuffle=True
            )
        self.loss_func = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing
        )  # 对齐：标签平滑

    def _build_optimizer(self, params):
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(
                params, lr=self.lr, weight_decay=self.weight_decay, betas=(0.9, 0.999)
            )
        elif self.optimizer_name == "adam":
            return torch.optim.Adam(
                params, lr=self.lr, weight_decay=self.weight_decay, betas=(0.9, 0.999)
            )
        else:
            return torch.optim.SGD(
                params, lr=self.lr, momentum=0.9, weight_decay=self.weight_decay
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
            eta_min=self.lr * self.eta_min_factor,
        )
        return (
            torch.optim.lr_scheduler.SequentialLR(optimizer, scheds + [cosine], miles)
            if warm > 0
            else cosine
        )

    def train(self, net, glob_server_net, momentum):
        net.train()
        glob_server_net.train()
        opt_client = self._build_optimizer(net.parameters())
        opt_server = self._build_optimizer(glob_server_net.parameters())
        sch_client = self._build_scheduler(opt_client)
        sch_server = self._build_scheduler(opt_server)

        scaler_server = torch_amp.GradScaler(enabled=self.use_amp)

        client_time = 0.0
        server_time = 0.0

        for e in range(self.local_ep):
            for bidx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.device), labels.to(self.device)

                # -------- 前向：客户端 --------
                t0 = time.time()
                fx = net(images)  # 需保留计算图
                client_time += time.time() - t0

                # 将激活作为“可导张量”交给 server
                client_fx = fx.detach().requires_grad_(True)

                # -------- 前向+反向（带 AMP）：服务器端，得到 dfx --------
                t1 = time.time()
                opt_server.zero_grad(set_to_none=True)
                if scaler_server.is_enabled():
                    with torch_amp.autocast():
                        fx_server = glob_server_net(client_fx)
                        loss = self.loss_func(fx_server, labels)
                    scaler_server.scale(
                        loss
                    ).backward()  # 产生 client_fx.grad 以及 server 参数梯度
                    dfx = client_fx.grad.detach()
                    scaler_server.step(opt_server)
                    scaler_server.update()
                else:
                    fx_server = glob_server_net(client_fx)
                    loss = self.loss_func(fx_server, labels)
                    loss.backward()
                    dfx = client_fx.grad.detach()
                    opt_server.step()
                server_time += time.time() - t1

                # -------- 反向：客户端（用 dfx 继续回传到 client 模型）--------
                t2 = time.time()
                opt_client.zero_grad(set_to_none=True)
                fx.backward(dfx)  # 将 server 端的梯度传回 client
                opt_client.step()
                client_time += time.time() - t2

                if self.verbose and bidx % 10 == 0:
                    lr_c = opt_client.param_groups[0]["lr"]
                    lr_s = opt_server.param_groups[0]["lr"]
                    print(
                        f"[Local e{e}] step {bidx}  LR(client/server)={lr_c:.3e}/{lr_s:.3e}  Loss={loss.item():.4f}"
                    )

            # —— 与其它方法一致：按本地 epoch 调度 ——
            sch_client.step()
            sch_server.step()

        return net.state_dict(), glob_server_net.state_dict(), client_time, server_time

    def test(self, net: ClientSide, glob_server_net: ServerSide, device):
        net.eval()
        glob_server_net.eval()
        right_cnt, loss = 0, 0.0
        for images, labels in self.ldr_test:
            images, labels = images.to(self.device), labels.to(self.device)
            fx = net(images)
            client_fx = fx.detach()  # 不需要 requires_grad
            fx_server = forward_server(client_fx, glob_server_net, device)
            loss += F.cross_entropy(fx_server, labels, reduction="sum").item()
            y_pred = fx_server.data.max(1, keepdim=True)[1]
            right_cnt += y_pred.eq(labels.data.view_as(y_pred)).long().cpu().sum()
        loss /= len(self.ldr_test.dataset)
        accuracy = 100.0 * right_cnt / len(self.ldr_test.dataset)
        return accuracy, loss


class SplitFL:

    def __init__(
        self,
        client_num,
        client_cmp,
        server_cmp,
        use_data,
        use_model,
        lr,
        device,
        glob_client_model: ClientSide,
        glob_server_model: ServerSide,
        stop_time=1000,
        optimizer_name="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        local_ep=5,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,
        verbose=False,
    ):
        self.client_num = client_num
        self.glob_client_model = glob_client_model
        self.glob_server_model = glob_server_model
        self.loss_func = nn.CrossEntropyLoss()
        self.lr = lr
        self.device = device
        self.client_cmp = client_cmp
        self.client_cmp_arr = gen_client_cmp(client_num, heterogeneous_strategy_dict[client_cmp])
        self.server_cmp = server_cmp
        self.use_model = use_model
        self.use_data = use_data
        self.stop_time = stop_time
        self.optimizer_name = optimizer_name.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.local_ep = int(local_ep)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)

    def train(self, epoch, train_datasets, test_dataset, log, batch_size, data_file, momentum, lr_update_strategy=None):
        self.glob_client_model.train()
        self.glob_server_model.train()

        self.glob_client_model.to(self.device)
        self.glob_server_model.to(self.device)

        server_time = 0

        dic = {
            'client_num': self.client_num,
            'client_cmp': self.client_cmp,
            'use_model': self.use_model,
            'use_data': self.use_data,
            'server_cmp': self.server_cmp,
            'lr': self.lr
        }
        if data_file is not None:
            save_file_to_json(dic, data_file)
        for iter in range(epoch):

            lr = lr_update_strategy(iter) if lr_update_strategy else self.lr

            w_locals_client = []
            w_locals_server = []
            longest_time = 0
            for idx in range(self.client_num):
                local = Client(
                    idx,
                    lr,
                    self.device,
                    train_datasets[idx],
                    test_dataset,
                    batch_size,
                    optimizer_name=self.optimizer_name,         # NEW
                    weight_decay=self.weight_decay,            # NEW
                    label_smoothing=self.label_smoothing,      # NEW
                    local_ep=self.local_ep,                    # NEW
                    warmup_local_epochs=self.warmup_local_epochs,  # NEW
                    eta_min_factor=self.eta_min_factor,        # NEW
                    use_amp=self.use_amp,                      # NEW（CUDA 上默认 True）
                    verbose=self.verbose,                      # NEW
                )

                # 每个客户端都从最新的全局模型开始
                local_client_model = copy.deepcopy(self.glob_client_model).to(self.device)
                local_server_model = copy.deepcopy(self.glob_server_model).to(self.device)

                # 训练并获取两个模型的更新
                w_client, w_server, client_model_time, server_model_time = local.train(
                    local_client_model, local_server_model, momentum
                )

                train_time = self.get_real_train_time(client_model_time, server_model_time, self.client_cmp_arr[idx])
                longest_time = max(train_time, longest_time)

                w_locals_client.append(w_client)
                w_locals_server.append(w_server) # 收集服务器模型更新

            # 分别聚合客户端和服务器模型
            glob_client_param = FedAvg(w_locals_client)
            glob_server_param = FedAvg(w_locals_server)

            self.glob_client_model.load_state_dict(glob_client_param)
            self.glob_server_model.load_state_dict(glob_server_param) # 更新全局服务器模型

            server_time += longest_time
            acc, loss = self.test(test_dataset, batch_size)

            if data_file is not None:
                save_file_to_json({'epoch': epoch,
                               'server_time': server_time,
                               'acc': float(acc),
                               'loss': float(loss)}, data_file)
            log.print(f'epoch: {iter}, server_time: {server_time}, acc: {acc}, loss: {loss}')
            if server_time > self.stop_time:
                log.print(f"stop iter, epoch: {epoch}, server_time; {server_time}")
                break
        return dic

    def test(self, test_dataset, batch_size):
        local = Client(0, self.lr, self.device, None, test_dataset, batch_size)
        return local.test(self.glob_client_model, self.glob_server_model, self.device)

    def get_real_train_time(self, client_time, server_time, client_cmp):
        return client_time / client_cmp + server_time / self.server_cmp


if __name__ == "__main__":

    from models.Model import get_model
    from models.FederatedData import FederatedDataset
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "non-iid":
        iid = False
        alpha = 0.5
        log_file = "RamFed-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "RamFed-iid.log"

    client_num = 4
    use_data = 'tinyimagenet'
    use_model = 'resnet'
    client_cmp = 3
    server_cmp = 1
    lr = 0.0005
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    glob_client_model, glob_server_model = get_model(use_data, use_model, True)
    fed_data = FederatedDataset(use_data, client_num, ratios=[0.25] * client_num, is_iid=iid, alpha=alpha)
    batch_size = 128
    momentum = 0.5

    split_fl = SplitFL(
        client_num=client_num,
        client_cmp=client_cmp,
        server_cmp=server_cmp,
        use_data=use_data,
        use_model=use_model,
        lr=0.0005,                     # 与统一家族保持一致
        device=device,
        glob_client_model=glob_client_model,
        glob_server_model=glob_server_model,
        stop_time=500,
        # —— 统一开关 —— 
        optimizer_name="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        local_ep=10,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,                  # None → CUDA 上自动启用 AMP
        verbose=False,
    )

    split_fl.train(
        1000, 
        fed_data.train_datas, 
        fed_data.test_dataset, 
        MyLog(log_file), 
        batch_size, 
        None, 
        momentum)
