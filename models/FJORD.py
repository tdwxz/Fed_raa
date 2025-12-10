import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from typing import List, Dict, Tuple
import random
import copy
import numpy as np
from torch.utils.data import DataLoader
import time
from models.test import test_img
from utils.tool import (
    MyLog,
    save_file_to_json,
    float_to_str,
    generate_mat_size_from_layer_name,
)
from models.Model import get_model, MAT_NAME
from models.FederatedData import FederatedDataset
from torch.cuda import amp as torch_amp


# 手动设置需要mask的层

MASK_LAYERS = {
    "cnn": {
        "mnist": [
            "conv2.weight",
            "conv2.bias",
            "bn2.weight",
            "bn2.bias",
            "conv3.weight",
            "conv3.bias",
            "bn3.weight",
            "bn3.bias",
            "fc1.weight",
            "fc1.bias",
        ],
        "cifar10": [
            "conv2.weight",
            "conv2.bias",
            "bn2.weight",
            "bn2.bias",
            "conv3.weight",
            "conv3.bias",
            "bn3.weight",
            "bn3.bias",
            "fc1.weight",
            "fc1.bias",
        ],
        "cifar100": [],
    },
    "mlp": {
        "mnist": [],
        "cifar10": [],
        "cifar100": [],
    },
}


def get_od_masks(net: torch.nn.Module, p: float, model_name: str, dataset_name: str):
    masks = {}
    for name, param in net.named_parameters():
        if name not in MAT_NAME[model_name][dataset_name]:
            continue
        K = param.shape[0]
        keep = int(np.ceil(K * p))
        mask = torch.zeros_like(param)
        mask[:keep] = 1
        masks[name] = mask
    return masks


def apply_mask_to_net(net: nn.Module, masks: dict):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                param.data.mul_(masks[name].to(param.device))


def aggregate_updates(global_model: nn.Module, client_updates: list[dict]):
    """
    一个简化且正确的联邦平均聚合函数。
    它接收客户端发送的“更新增量” (w_local - w_global)，并将其平均后应用到全局模型。
    """
    # 初始化一个空的 state_dict 用于累加所有客户端的更新增量
    update_accumulator = {
        name: torch.zeros_like(param)
        for name, param in global_model.state_dict().items()
    }

    # 累加所有客户端的更新增量
    for update in client_updates:
        for name, param_delta in update.items():
            update_accumulator[name] += param_delta.to(update_accumulator[name].device)

    # 对累加的增量进行平均
    with torch.no_grad():
        for name, param in global_model.state_dict().items():
            # 平均增量
            avg_delta = update_accumulator[name] / len(client_updates)
            # 应用到全局模型
            param.add_(avg_delta)


class LocalUpdate:
    def __init__(
        self,
        learning_rate,
        batch_size,
        local_ep,
        device,
        momentum,
        dataset,
        # --- 与 MyRamFed / Rolex 对齐的超参 ---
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
        self.optimizer_name = str(optimizer_name).lower()
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.ldr_train = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def _build_optimizer(self, net: nn.Module):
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
        else:  # sgd
            return torch.optim.SGD(
                net.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay,
            )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer):
        total_e = self.local_ep
        warmup_e = max(0, min(self.warmup_local_epochs, total_e))
        schedulers, milestones = [], []
        if warmup_e > 0:
            schedulers.append(
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_e
                )
            )
            milestones.append(warmup_e)
        t_max = max(1, total_e - warmup_e)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=self.learning_rate * self.eta_min_factor
        )
        if warmup_e > 0:
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[schedulers[0], cosine], milestones=milestones
            )
        return cosine

    def train(self, net: nn.Module, mask):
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

                # —— 保留 FJORD 现有做法：每步更新后立刻重新施加 mask ——
                apply_mask_to_net(net, mask)

                if self.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local e{e}] step {batch_idx}  LR={optimizer.param_groups[0]['lr']:.6e}  Loss={loss.item():.4f}"
                    )

                batch_loss.append(loss.item())

            scheduler.step()
            if batch_loss:
                epoch_loss.append(sum(batch_loss) / len(batch_loss))

        optimizer.zero_grad(set_to_none=True)
        return net.state_dict(), (
            sum(epoch_loss) / len(epoch_loss) if epoch_loss else 0.0
        )


class FJORD:
    def __init__(
        self,
        client_num: int,
        client_rate: float,
        client_p_max: list[float],
        p_options: List[float],
        global_net: nn.Module,
        client_comp: list[float],
        dataset_name: str,
        model_name: str,
        learning_rate: float,
        local_ep: int,
        momentum: float,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        stop_time: float = 1000.0,
        # --- NEW: 与 MyRamFed / Rolex 对齐 ---
        optimizer: str = "adamw",
        weight_decay: float = 0.05,
        label_smoothing: float = 0.1,
        warmup_local_epochs: int = 1,
        eta_min_factor: float = 0.1,
        use_amp: bool | None = None,
        verbose: bool = False,
    ):
        self.client_num = client_num
        self.client_p_max = client_p_max
        self.global_net = global_net
        self.client_rate = client_rate
        self.client_comp = client_comp
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.local_ep = local_ep
        self.momentum = momentum
        self.batch_size = batch_size
        self.device = device
        # self.locals: list[LocalUpdate] = [None for _ in range(client_num)]
        self.p_options = sorted(p_options)
        self.server_time = 0.0
        self.stop_time = stop_time
        # ... 原有赋值 ...
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)

    def train(
        self,
        epochs: int,
        train_datas: list[torch.utils.data.Dataset],
        test_data: torch.utils.data.Dataset,
        log: MyLog,
        data_file: str = None,
        lr_update_strategy=None,
    ):
        locals = [None for _ in range(len(train_datas))]
        for epoch in range(epochs):
            print(f"Epoch {epoch}/{epochs}")
            lr = lr_update_strategy(epoch) if lr_update_strategy else self.learning_rate
            selected_clients_id = random.sample(
                range(self.client_num), k=int(self.client_num * self.client_rate)
            )
            updates = []
            longest_comp_time = 0.0
            longest_p = None
            masks = []
            for client_id in selected_clients_id:
                if locals[client_id % len(train_datas)] is None:
                    locals[client_id % len(train_datas)] = LocalUpdate(
                        learning_rate=lr,
                        batch_size=self.batch_size,
                        local_ep=self.local_ep,
                        device=self.device,
                        momentum=self.momentum,
                        dataset=train_datas[client_id % len(train_datas)],
                        # --- 与 MyRamFed / Rolex 对齐 ---
                        optimizer_name=self.optimizer,
                        weight_decay=self.weight_decay,
                        label_smoothing=self.label_smoothing,
                        warmup_local_epochs=self.warmup_local_epochs,
                        eta_min_factor=self.eta_min_factor,
                        use_amp=self.use_amp,
                        verbose=self.verbose,
                    )
                # 根据客户端的p_max生成mask
                ps = [p for p in self.p_options if p <= self.client_p_max[client_id]]
                p = random.choice(ps)
                # print(p)
                mask = get_od_masks(
                    self.global_net, p, self.model_name, self.dataset_name
                )
                masks.append(mask)
                client_net = copy.deepcopy(self.global_net)
                # log.print(client_net.state_dict())
                apply_mask_to_net(client_net, mask)
                # print("参数mask应用正确")
                acc, loss = test_img(
                    client_net,
                    train_datas[client_id % len(train_datas)],
                    self.batch_size,
                    self.device,
                )
                print(
                    f"  客户端 {client_id} (容量: {p*100}%) 开始训练，初始精度: {acc:.4f}, 损失: {loss:.4f}"
                )
                start = time.time()
                _, loss = locals[client_id % len(train_datas)].train(
                    net=client_net, mask=mask
                )
                run_time = time.time() - start
                acc, loss = test_img(
                    client_net,
                    train_datas[client_id % len(train_datas)],
                    self.batch_size,
                    self.device,
                )
                print(
                    f"  客户端 {client_id} (容量: {p*100}%) 开始训练，结束精度: {acc:.4f}, 损失: {loss:.4f}"
                )
                real_time = self.get_real_time(run_time, client_id, p)
                longest_comp_time = max(longest_comp_time, real_time)
                updates.append((client_net.state_dict(), p))
            # 服务器端聚合更新
            self.aggregate_updates(updates)
            self.server_time += longest_comp_time
            acc, loss = test_img(
                self.global_net, test_data, self.batch_size, self.device
            )
            if data_file is not None:
                save_file_to_json(
                    {
                        "epoch": epoch,
                        "clients": selected_clients_id,
                        "client_rate": self.client_rate,
                        "client_comp": self.client_comp,
                        "model_name": self.model_name,
                        "dataset_name": self.dataset_name,
                        "client_p_max": self.client_p_max,
                        "p_options": self.p_options,
                        "server_time": (self.server_time),
                        "loss": float(loss),
                        "accuracy": float(acc),
                    },
                    data_file,
                )
            log.print(
                f"epoch: {epoch}, server_time: {self.server_time:.2f}, acc: {acc:.2f}, loss: {loss:.2f}"
            )
            if self.server_time >= self.stop_time:
                log.print(
                    f"Stopping training at epoch {epoch}, server_time: {self.server_time:.2f}"
                )
                break

    def aggregate_updates(
        self, client_updates: List[Tuple[Dict[str, torch.Tensor], float]]
    ):
        """
        根据 FJORD 论文中的公式聚合更新，使用直接覆盖方式而非增量。

        参数:
        client_updates (List): 一个元组列表，每个元组包含 (客户端模型状态, 客户端的 p)。
        """
        global_state = self.global_net.state_dict()
        # print("Before update:", global_state["conv1.weight"][0, 0, 0, 0])
        new_global_state = copy.deepcopy(global_state)

        # 遍历模型的每一个参数
        with torch.no_grad():
            for name, param in global_state.items():
                if not name.endswith("bias") and not name.endswith("weight"):
                    continue

                # 按 p_options 定义的"层级"或"壳"进行聚合
                last_shell_idx = 0
                for p_val in self.p_options:
                    # 确定当前 p 值对应的神经元/通道索引
                    shell_idx = int(np.ceil(param.shape[0] * p_val))
                    if shell_idx <= last_shell_idx:
                        continue

                    # 找到所有能够训练到这个层级的客户端
                    eligible_clients = [
                        state for state, p_max in client_updates if p_max >= p_val
                    ]
                    if not eligible_clients:
                        continue

                    # 从符合条件的客户端中聚合这个"壳"的参数
                    shell_params = []
                    for state in eligible_clients:
                        # 直接使用客户端参数
                        shell_params.append(state[name][last_shell_idx:shell_idx])

                    # 计算平均参数并应用
                    if shell_params:
                        avg_shell_param = torch.stack(shell_params).mean(dim=0)
                        # 直接覆盖对应位置的参数，而不是加上增量
                        new_global_state[name][
                            last_shell_idx:shell_idx
                        ] = avg_shell_param

                    last_shell_idx = shell_idx

        # 加载更新后的全局模型状态
        self.global_net.load_state_dict(new_global_state)
        # print("After update:", self.global_net.state_dict()["conv1.weight"][0, 0, 0, 0])

    def get_real_time(self, longest_comp_time: float, client_id: int, p) -> float:
        """
        计算实际的时间消耗，考虑到客户端的计算能力。
        """
        return longest_comp_time / self.client_comp[client_id] * p


if __name__ == "__main__":
    client_num = 100
    client_rate = 0.04
    client_p_max = random.choices([0.25, 0.5, 0.8, 1.0], k=client_num)
    print(client_p_max)
    p_options = [0.25, 0.5, 0.75, 1.0]
    client_comp = []
    for idx in range(client_num):
        if client_p_max[idx] == 0.25:
            client_comp.append(1.0)
        elif client_p_max[idx] == 0.5:
            client_comp.append(3.0)
        elif client_p_max[idx] == 0.8:
            client_comp.append(4.0)
        else:
            client_comp.append(5.0)
    dataset_name = "tinyimagenet"
    model_name = "resnet"
    learning_rate = 0.0005
    local_ep = 5
    momentum = 0.9
    batch_size = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fed_data = FederatedDataset(dataset_name, 100, ratios=[0.25] * 100, is_iid=False, alpha=0.5)
    global_net = get_model(data_name=dataset_name, model_name=model_name)
    global_net.to(device)
    # 这里可以添加测试代码
    fjord = FJORD(
        client_num=client_num,
        client_rate=client_rate,
        client_p_max=client_p_max,
        p_options=p_options,
        global_net=global_net,
        client_comp=client_comp,
        dataset_name=dataset_name,
        model_name=model_name,
        learning_rate=0.0005,   # 与 MyRamFed / Rolex 对齐
        local_ep=10,
        momentum=0.9,
        batch_size=128,
        device=device,
        stop_time=700.0,
        # --- 新增对齐参数 ---
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,           # None → CUDA 上自动启用 AMP
        verbose=False,
    )
    fjord.train(
        500,
        train_datas=fed_data.train_datas,
        test_data=fed_data.test_dataset,
        log=MyLog("FJORD1_non-iid.out"),
    )
