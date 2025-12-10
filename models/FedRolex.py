import torch.nn as nn
import torch
from torch.utils.data import DataLoader
import numpy as np
from models.Model import MAT_NAME
import random
import copy
from models.test import test_img
from utils.tool import (
    MyLog,
    save_file_to_json,
    float_to_str,
    generate_mat_size_from_layer_name,
)
import time
from torch.cuda import amp as torch_amp

def get_parameter_shapes(net: nn.Module, use_data, use_model):
    """这一层用于控制哪些层需要被分割, 后期直接构成配置"""
    shapes = {}
    for name, param in net.named_parameters():
        if name not in MAT_NAME[use_model][use_data]:
            continue
        shapes[name] = param.shape
    return shapes

def get_rolling_submodel_masks(global_model_shapes, capacity_ratio, round_idx):
    """
    为每一层生成一个mask张量，保留需要的神经元，其余为0。
    mask的shape与参数shape一致，保留的索引位置为1，其余为0。
    """
    submodel_masks = {}
    # round_idx = 0  # 取消滚动分割
    for name, shape in global_model_shapes.items():
        # K_i: 该层的总节点数（这里是输出通道数）
        K_i = shape[0]
        # submodel_size: 子模型在该层的大小
        submodel_size = int(np.floor(capacity_ratio * K_i))
        # j_hat: 根据论文公式(4)的 j_hat = j mod K_i
        j_hat = round_idx % K_i
        if j_hat + submodel_size <= K_i:
            indices = list(range(j_hat, j_hat + submodel_size))
        else:
            part1 = list(range(j_hat, K_i))
            remaining_size = submodel_size - len(part1)
            part2 = list(range(0, remaining_size))
            indices = part1 + part2
        # 创建mask
        mask = torch.zeros(shape, dtype=torch.float32)
        mask[indices] = 1  # 只在第0维（输出通道/神经元）保留
        submodel_masks[name] = mask
    return submodel_masks

def apply_mask_to_net(net: nn.Module, masks: dict):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                param.data.mul_(masks[name].to(param.device))

def aggregate_updates_old(global_model, client_updates, all_client_indices):
    global_state_dict = global_model.state_dict()

    update_accumulator = {
        name: torch.zeros_like(param) for name, param in global_state_dict.items()
    }
    update_counter = {
        name: torch.zeros_like(param) for name, param in global_state_dict.items()
    }

    for i in range(len(client_updates)):
        submodel_state_dict = client_updates[i]
        indices = all_client_indices[i]

        for name, param in submodel_state_dict.items():
            if name in indices:
                # 对于可变参数，只更新被提取的部分
                idx_tuple = np.ix_(indices[name])  # 创建索引元组
                # 注意: 这里的实现需要根据参数的维度进行调整
                if param.dim() > 1:
                    # 简化处理，只考虑输出通道
                    update_accumulator[name][idx_tuple] += param.cpu()
                    update_counter[name][idx_tuple] += 1
                else:
                    update_accumulator[name][idx_tuple] += param.cpu()
                    update_counter[name][idx_tuple] += 1
            else:
                # 对于固定参数，直接累加
                update_accumulator[name] += param.cpu()
                update_counter[name] += 1

    # 计算平均值并更新全局模型
    with torch.no_grad():
        for name in global_state_dict:
            # 避免除以零
            update_counter[name][update_counter[name] == 0] = 1

            # 更新全局模型参数
            global_state_dict[name].copy_(
                update_accumulator[name] / update_counter[name]
            )

def aggregate_updates(global_model, client_updates, all_client_indices):
    """
    单客户端时直接覆盖全局模型参数，多客户端时按mask加权平均
    """
    if len(client_updates) == 1:
        # 单客户端情况：直接覆盖（现有代码保持不变）
        client_state = client_updates[0]
        client_indices = all_client_indices[0]
        global_state_dict = global_model.state_dict()
        with torch.no_grad():
            for name, param in client_state.items():
                # 对于 BatchNorm 的统计量，直接复制
                if any(keyword in name for keyword in ['running_mean', 'running_var', 'num_batches_tracked']):
                    global_state_dict[name].copy_(param)
                # 对于在客户端训练的可学习参数（有mask）
                elif name in client_indices:
                    indices = client_indices[name]
                    if isinstance(indices, torch.Tensor):
                        # 如果是tensor mask，按mask覆盖
                        mask = indices.to(param.device)
                        global_state_dict[name].copy_(global_state_dict[name] * (1 - mask) + param * mask)
                    else:
                        # 如果是索引列表，按索引覆盖
                        global_state_dict[name][indices] = param[indices]
                # 对于可训练参数但不在client_indices中的（如第一层和最后一层）
                elif name.endswith('weight') or name.endswith('bias'):
                    # 这些层在训练时没有被mask，所以直接复制
                    global_state_dict[name].copy_(param)
                # 其他参数保持不变
        global_model.load_state_dict(global_state_dict)
    else:
        # 多客户端情况：加权平均聚合
        global_state_dict = global_model.state_dict()
        # 初始化累加器和计数器
        param_accumulator = {}
        param_counter = {}
        for name in global_state_dict.keys():
            param_accumulator[name] = torch.zeros_like(global_state_dict[name])
            param_counter[name] = torch.zeros_like(global_state_dict[name])
        with torch.no_grad():
            # 遍历所有客户端
            for i, client_state in enumerate(client_updates):
                client_indices = all_client_indices[i]

                for name, param in client_state.items():
                    # 对于 BatchNorm 的统计量，直接累加（后续取平均）
                    if any(keyword in name for keyword in ['running_mean', 'running_var', 'num_batches_tracked']):
                        param_accumulator[name] += param
                        param_counter[name] += 1         
                    # 对于在客户端训练的可学习参数（有mask）
                    elif name in client_indices:
                        indices = client_indices[name]
                        if isinstance(indices, torch.Tensor):
                            # 如果是tensor mask
                            mask = indices.to(param.device)
                            # 只在被训练的位置累加参数
                            param_accumulator[name] += param * mask
                            # 统计每个位置被训练的次数
                            param_counter[name] += mask
                        else:
                            # 如果是索引列表
                            param_accumulator[name][indices] += param[indices]
                            param_counter[name][indices] += 1

                    # 对于可训练参数但不在client_indices中的（如第一层和最后一层）
                    elif name.endswith('weight') or name.endswith('bias'):
                        # 这些层所有客户端都训练，直接累加
                        param_accumulator[name] += param
                        param_counter[name] += 1

            # 计算加权平均并更新全局模型
            for name in global_state_dict.keys():
                # 避免除以零
                param_counter[name][param_counter[name] == 0] = 1
                # 计算加权平均
                averaged_param = param_accumulator[name] / param_counter[name]
                # 对于有mask的参数，需要保留未被训练的部分
                if name in all_client_indices[0] and isinstance(all_client_indices[0][name], torch.Tensor):
                    # 计算所有客户端的mask并集
                    total_mask = torch.zeros_like(global_state_dict[name])
                    for client_indices in all_client_indices:
                        if name in client_indices:
                            mask = client_indices[name].to(global_state_dict[name].device)
                            total_mask = torch.maximum(total_mask, mask)
                    # 只更新被训练过的部分，未训练的部分保持原值
                    global_state_dict[name] = global_state_dict[name] * (1 - total_mask) + averaged_param * total_mask
                else:
                    # 对于没有mask的参数，直接使用平均值
                    global_state_dict[name].copy_(averaged_param)
        global_model.load_state_dict(global_state_dict)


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
        self.optimizer_name = str(optimizer_name).lower()
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.ldr_train = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    def train(self, net: nn.Module, mask):
        net.train()
        for p in net.parameters():
            p.requires_grad = True

        # --- Optimizer 与 MyRamFed 保持一致 ---
        if self.optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999),
            )
        elif self.optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999),
            )
        else:
            optimizer = torch.optim.SGD(
                net.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay,
            )

        # --- Warmup + Cosine (按本地 epoch) ---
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
        scheduler = (
            torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[schedulers[0], cosine], milestones=milestones
            )
            if warmup_e > 0
            else cosine
        )

        scaler = torch_amp.GradScaler(enabled=self.use_amp)

        epoch_loss = []
        for e in range(total_e):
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

                # —— 与 FedRolex 现有逻辑保持：每 step 后重新施加 mask ——
                apply_mask_to_net(net, mask)

                if self.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local e{e}] step {batch_idx}  LR={optimizer.param_groups[0]['lr']:.6e}  Loss={loss.item():.4f}"
                    )

                batch_loss.append(loss.item())

            scheduler.step()
            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))

        optimizer.zero_grad(set_to_none=True)
        return net.state_dict(), sum(epoch_loss) / max(1, len(epoch_loss))


class FedRolex:
    def __init__(
        self,
        client_num: int,
        client_rate: float,
        global_net: nn.Module,
        client_capacities: list[float],
        client_comp: list[float],
        dataset_name: str,
        model_name: str,
        learning_rate: float,
        local_ep: int,
        momentum: float,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        stop_time: float = 1000.0,
        # --- NEW: 与 MyRamFed.LocalUpdate 对齐的超参 ---
        optimizer: str = "adamw",
        weight_decay: float = 0.05,
        label_smoothing: float = 0.1,
        warmup_local_epochs: int = 1,
        eta_min_factor: float = 0.1,
        use_amp: bool | None = None,
        verbose: bool = False,
    ):
        self.client_num = client_num
        self.learning_rate = learning_rate
        self.global_net = global_net
        self.client_capacities = client_capacities
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.device = device
        self.local_ep = local_ep
        self.momentum = momentum
        self.batch_size = batch_size
        self.client_rate = client_rate
        self.server_time = 0.0
        self.locals = [None for _ in range(client_num)]
        self.client_comp = client_comp
        self.stop_time = stop_time
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        # 如果未显式指定 use_amp，则在 CUDA 下默认开启
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)

    def train(self, 
              epochs: int, 
              train_data: list[torch.utils.data.Dataset], 
              test_data: torch.utils.data.Dataset,
              log: MyLog,
              data_file: str = None,
              lr_update_strategy=None
              ):
        for epoch in range(epochs):
            lr = lr_update_strategy(epoch) if lr_update_strategy else self.learning_rate
            updates = []
            # 随机选取客户端
            selected_clients = random.sample(range(self.client_num), int(self.client_num * self.client_rate))
            # 获取所有客户端端的子模型mask
            all_client_indices = [
                get_rolling_submodel_masks(
                    get_parameter_shapes(
                        self.global_net, self.dataset_name, self.model_name
                    ),
                    self.client_capacities[client_id],
                    epoch
                )
                for client_id in selected_clients
            ]
            longest_comp_time = 0.0
            for idx, client_id in enumerate(selected_clients):
                # 根据子模型masks提取子模型
                submodel_indices = all_client_indices[idx]
                client_net = copy.deepcopy(self.global_net)
                pre_mask_acc, _ = test_img(client_net, test_data, self.batch_size, self.device)
                apply_mask_to_net(client_net, submodel_indices)
                # 客户端本地训练
                self.locals[client_id] = LocalUpdate(
                    learning_rate=lr,
                    batch_size=self.batch_size,
                    local_ep=self.local_ep,
                    device=self.device,
                    momentum=self.momentum,
                    dataset=train_data[client_id],
                    optimizer_name=self.optimizer,           # NEW
                    weight_decay=self.weight_decay,          # NEW
                    label_smoothing=self.label_smoothing,    # NEW
                    warmup_local_epochs=self.warmup_local_epochs,  # NEW
                    eta_min_factor=self.eta_min_factor,      # NEW
                    use_amp=self.use_amp,                    # NEW
                    verbose=self.verbose,                    # NEW
                )
                local_update: LocalUpdate = self.locals[client_id]
                pre_acc, _ = test_img(client_net, test_data, self.batch_size, self.device)
                start = time.time()
                _, train_loss = local_update.train(client_net, submodel_indices)
                run_time = time.time() - start
                real_time = self.get_real_time(run_time, client_id)
                after_acc, _ = test_img(client_net, test_data, self.batch_size, self.device)
                longest_comp_time = max(longest_comp_time, real_time)
                print(f"客户端 {client_id} (容量: {self.client_capacities[client_id]*100}%) 完成本地训练，损失: {train_loss:.4f}, mask前训练精度: {pre_mask_acc:.2f}, 训练前测试精度: {pre_acc:.2f}, 训练后测试精度: {after_acc:.2f}")
                updates.append(client_net.state_dict())
            # 服务器端聚合更新
            aggregate_updates(self.global_net, updates, all_client_indices)
            if len(selected_clients) == 1:
                client_state = updates[0]
                global_state = self.global_net.state_dict()
                for name in global_state.keys():
                    if name in client_state:
                        global_param = global_state[name]
                        client_param = client_state[name]
                        if not torch.allclose(global_param, client_param, atol=1e-6):
                            if torch.is_floating_point(global_param):
                                print(f"参数 {name} 不一致！全局均值: {global_param.mean():.6f}, 客户端均值: {client_param.mean():.6f}")
                            elif global_param.numel() == 1:  # 标量参数
                                print(f"参数 {name} 不一致！全局: {global_param.item()}, 客户端: {client_param.item()}")
                            else:
                                print(f"参数 {name} 不一致！(形状: {global_param.shape})")
                        else:
                            print(f"参数 {name} 完全一致")
                    else:
                        print(f"参数 {name} 在客户端状态中缺失")          # apply_mask_to_net(self.global_net, all_client_indices[0])
            self.server_time += longest_comp_time
            # 测试这一次 epoch 的精度
            acc, loss = test_img(self.global_net, test_data, self.batch_size, self.device)
            if data_file is not None:
                save_file_to_json(
                    {
                        "epoch": epoch,
                        "clients": selected_clients,
                        "client_capacities": self.client_capacities,
                        "client_comp": self.client_comp,
                        "model_name": self.model_name,
                        "dataset_name": self.dataset_name,
                        "server_time": (self.server_time),
                        "loss": float(loss),
                        "accuracy": float(acc),
                    }, data_file
                )
            log.print(f"epoch: {epoch}/{epochs}, server_time: {self.server_time}, loss: {loss:.4f}, accuracy: {acc:.2f}")
            if self.server_time >= self.stop_time:
                break

    def get_real_time(self, longest_comp_time, client_id):
        """计算客户端真正的计算时间
        """
        return longest_comp_time / self.client_comp[client_id] * self.client_capacities[client_id]


if __name__ == "__main__":
    from models.Model import get_model
    from models.FederatedData import FederatedDataset
    client_num = 100
    client_rate = 0.04
    client_capacities = random.choices([1.0, 0.75, 0.5, 0.25], k=client_num)
    client_comp = []
    for idx in range(client_num):
        if client_capacities[idx] == 0.25:
            client_comp.append(1.0)
        elif client_capacities[idx] == 0.5:
            client_comp.append(3.0)
        elif client_capacities[idx] == 0.75:
            client_comp.append(4.0)
        else:
            client_comp.append(5.0)
    dataset_name = "tinyimagenet"
    model_name = "resnet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fed_data = FederatedDataset(dataset_name, client_num, ratios=[0.25] * client_num, is_iid=False, alpha=0.5)
    global_net = get_model(data_name=dataset_name, model_name=model_name)
    global_net.to(device)
    fed_rolex = FedRolex(
        client_num=client_num,
        client_rate=client_rate,
        global_net=global_net,
        client_capacities=client_capacities,
        client_comp=client_comp,
        dataset_name=dataset_name,
        model_name=model_name,
        learning_rate=0.0005,      # 与 MyRamFed.args.lr 一致
        local_ep=10,               # 与 MyRamFed.args.local_ep 一致
        momentum=0.9,
        batch_size=128,            # 与 MyRamFed.args.local_bs 一致
        device=device,
        # —— 下面这些就是“除了模型外的变量一致”所需对齐的关键 —— 
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,              # None 表示：CUDA 上自动开启 AMP
        verbose=False,
        stop_time=500
    )
    fed_rolex.train(
        100,
        train_data=fed_data.train_datas,
        test_data=fed_data.test_dataset,
        log=MyLog("FedRolex_non-iid.log"),
    )
