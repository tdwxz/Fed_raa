import copy
import random
import time
import math
from models.Client import Clients, Client
from models.test import test_img, test_img_loader
from utils.tool import MyLog, save_file_to_json
import torch
from torch import nn
import numpy as np
from models.Data import Data
from torch.utils.data import DataLoader
from models.FederatedData import FederatedDataset
from torch.cuda import amp as torch_amp


def gen_client_cmp(client_num: int, heterogeneous_strategy: dict):
    """
    根据给定的客户端数量和异构策略分配异构客户端
    @param client_num:
    @param heterogeneous_strategy: 异构策略{计算能力: 所占比例}
    @return: client_cmp
    """
    client_cmp = []
    val_sum = 0  # 值的和
    max_key = -1  # 最大的key
    client_sum = 0  # 用于统计已经分配的数量
    # print(heterogeneous_strategy)
    for key in heterogeneous_strategy.keys():
        max_key = max(max_key, key)
        val_sum += heterogeneous_strategy[key]
        heterogeneous_strategy[key] = int(heterogeneous_strategy[key] * client_num)
        client_sum += heterogeneous_strategy[key]
    
    # 检查分配策略安全性, 比例和为1
    if round(val_sum) != 1:
        raise Exception(f"分配策略设备占比和不为1, val_sum: {round(val_sum)}")

    heterogeneous_strategy[key] = client_num - (
        client_sum - heterogeneous_strategy[key]
    )

    for key, val in heterogeneous_strategy.items():
        for i in range(val):
            client_cmp.append(key)
    return client_cmp


def get_sub_paras(w_glob, wmask: dict, target_neuron_idx):
    for name in wmask.keys():
        w_glob[name] *= wmask[name][target_neuron_idx]
    return w_glob


def get_ranks(net: nn.Module, layer_name: str):
    return torch.argsort(net.state_dict()[layer_name].view(-1))


def get_local_wmasks(net: nn.Module, range_list: list, mat_size: dict, device):
    """
    这是新的mask方法, 它接收两个参数:
    @param ranks: 神经网络的输入层.
    @param range_list: 对神经网络输入层的划分, 应该为长度为10的递增数列且总和为100.
    @param mat_size: （输出层神经元个数，隐层神经元个数）
    """
    local_masks_dict, opp_local_masks_dict = {}, {}
    for name in mat_size.keys():
        ranks = get_ranks(net, name)
        layer_mat_size = mat_size[name]
        local_masks = []
        opp_local_masks = []
        percent_range = [0]
        mask0 = torch.zeros_like(ranks)
        mask1 = torch.ones_like(ranks)
        if sum(range_list) != 100:
            raise Exception("range_list总和不为100")
        for i in range(len(range_list)):
            percent_range.append(range_list[i] + percent_range[-1])
        print("wmask percent_range: {}".format(percent_range))
        neuron_num = len(ranks)
        for idx in range(1, len(percent_range)):
            left = percent_range[idx - 1] / 100
            right = percent_range[idx] / 100
            x = copy.deepcopy(ranks)
            mask = torch.where(
                torch.logical_and(x >= neuron_num * left, x < neuron_num * right),
                mask1,
                mask0,
            )
            local_masks.append(mask.view(layer_mat_size).to(device))  # 200 * 784
            mask = torch.where(
                torch.logical_and(x >= neuron_num * left, x < neuron_num * right),
                mask0,
                mask1,
            )
            opp_local_masks.append(mask.view(layer_mat_size).to(device))
        local_masks_dict[name] = local_masks
        opp_local_masks_dict[name] = opp_local_masks
    return local_masks_dict, opp_local_masks_dict


def get_local_wmasks_new(net: nn.Module, range_list, mat_name, device):
    submodel_masks = {}
    with torch.no_grad():
        for name, shape in net.named_parameters():
            if name not in mat_name:
                continue
            submodel_masks[name] = []
            # K_i: 该层的总节点数（这里是输出通道数）
            shape = net.state_dict()[name].shape
            K_i = shape[0]
            for part_num in range_list:
                indices = list(range(0, math.ceil(K_i * part_num / 100)))
                # print(f"part_num: {part_num}, indices: {indices}")
                mask = torch.zeros(shape, dtype=torch.int)
                mask[indices] = 1
                mask = mask.to(device)
                submodel_masks[name].append(mask)
    return submodel_masks


def get_rolling_submodel_masks(
    global_model_shapes: nn.Module, capacity_ratio, round_idx, mat_name
):
    """
    capacity_ratio: 百分比 (如 50 表示 50%)
    round_idx: 当前该分区被训练的次数(从1开始或0开始都行, 只影响滚动起点)
    """
    # 若传入是张量，取纯 python 数
    if isinstance(capacity_ratio, torch.Tensor):
        capacity_ratio = capacity_ratio.detach().float().cpu().item()
    # 防御
    capacity_ratio = float(capacity_ratio)
    assert (
        0 < capacity_ratio <= 100
    ), f"capacity_ratio(百分比)需在(0,100], got {capacity_ratio}"
    ratio = capacity_ratio / 100.0  # 转成 0~1
    submodel_masks = {}
    for name, param in global_model_shapes.named_parameters():
        if name not in mat_name:
            continue
        K_i = param.shape[0]
        submodel_size = max(1, int(math.floor(ratio * K_i)))
        # 滚动起点：用 round_idx * submodel_size 而不是 round_idx * ratio * K_i 避免精度累积误差
        start = (round_idx * submodel_size) % K_i
        if start + submodel_size <= K_i:
            indices = list(range(start, start + submodel_size))
        else:
            part1 = list(range(start, K_i))
            remain = submodel_size - len(part1)
            part2 = list(range(0, remain))
            indices = part1 + part2
        mask = torch.zeros_like(param, dtype=torch.float32)
        mask[indices] = 1.0
        submodel_masks[name] = mask
    return submodel_masks


def apply_mask_to_net(net: nn.Module, masks: dict, target_neuron_idx):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                # print(f"name: {name}, mask: {masks[name][target_neuron_idx]}", )
                param.data.mul_(masks[name][target_neuron_idx])


def apply_rolling_mask_to_net(net: nn.Module, mask: dict):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name not in mask:
                continue
            param.data.mul_(mask[name])


class LocalUpdate:
    def __init__(self, args, dataloader):
        self.args = args
        self.dataloader = dataloader
        self.selected_clients = []

    def train(self, net, mask, target_neuron_idx):
        net.train()
        # train and update
        # === 超参（从 args 读取，给默认值）===
        base_lr = float(getattr(self.args, "lr", 1e-3))
        wd = float(getattr(self.args, "weight_decay", 0.05))
        opt_name = str(getattr(self.args, "optimizer", "adamw")).lower()
        use_amp = bool(
            getattr(self.args, "use_amp", False) and self.args.device.type == "cuda"
        )
        label_smoothing = float(getattr(self.args, "label_smoothing", 0.1))
        warmup_local_epochs = int(getattr(self.args, "warmup_local_epochs", 1))
        eta_min_factor = float(
            getattr(self.args, "eta_min_factor", 0.1)
        )  # 余弦最低学习率 = base_lr * 该因子

        # === 优化器 ===
        if opt_name == "adamw":
            optimizer = torch.optim.AdamW(
                net.parameters(), lr=base_lr, weight_decay=wd, betas=(0.9, 0.999)
            )
        elif opt_name == "adam":
            optimizer = torch.optim.Adam(
                net.parameters(), lr=base_lr, weight_decay=wd, betas=(0.9, 0.999)
            )
        else:
            optimizer = torch.optim.SGD(
                net.parameters(), lr=base_lr, momentum=0.9, weight_decay=wd
            )

        # === 调度器：按本地 epoch 做 warmup + cosine ===
        total_e = int(self.args.local_ep)
        warmup_e = max(0, min(warmup_local_epochs, total_e))
        schedulers = []
        milestones = []
        if warmup_e > 0:
            schedulers.append(
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_e
                )
            )
            milestones.append(warmup_e)
        t_max = max(1, total_e - warmup_e)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=base_lr * eta_min_factor
        )
        if warmup_e > 0:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[schedulers[0], cosine], milestones=milestones
            )
        else:
            scheduler = cosine

        # === AMP + 损失 ===
        scaler = torch_amp.GradScaler(enabled=use_amp)
        loss_func = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        epoch_loss = []
        for e in range(total_e):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.dataloader):
                images, labels = images.to(self.args.device), labels.to(
                    self.args.device
                )
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    with torch_amp.autocast():
                        logits = net(images)
                        loss = loss_func(logits, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = net(images)
                    loss = loss_func(logits, labels)
                    loss.backward()
                    optimizer.step()

                if self.args.verbose and batch_idx % 10 == 0:
                    print(
                        f"Local epoch {e} [{batch_idx * len(images)}/{len(self.dataloader.dataset)}] "
                        f"LR {optimizer.param_groups[0]['lr']:.6f} Loss {loss.item():.4f}"
                    )
                batch_loss.append(loss.item())

            # 每个本地 epoch 结束推进一次调度器
            scheduler.step()
            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))
        return net.state_dict(), sum(epoch_loss) / max(1, len(epoch_loss))


class UpdateModel:
    def __init__(self):
        self.w = None
        self.loss = None
        self.new_update = None
        self.update_time = 0
        self.target_neuron_idx = 0
        self.train_client_id = 0
        self.start_train_time = 0

    def __lt__(self, other):
        if isinstance(other, UpdateModel):
            return self.update_time > other.update_time
        return NotImplemented


def get_staleness(update: UpdateModel):
    return 1 / ((update.update_time - update.start_train_time) * 0.1 + 1)


class MyRamFed:
    def __init__(
        self,
        client_num: int,
        net_glob: nn.Module,
        heterogeneous_strategy: dict,
        part_array: list,
        K: int,
        args,
        device,
        data: FederatedDataset,
        mat_size,
        mat_name,
        open_client_local_test=False,
        stop_time=1000,
    ):
        self.args = args
        self.data = data
        self.dataloader_lst = self.get_dataloaders(data)
        self.client_num = client_num
        self.clients = Clients(client_num)
        self.net_glob = net_glob  # 这个是神经网络，无法用pickle保存
        self.heterogeneous_strategy = heterogeneous_strategy
        # 根据指定用户数量和指定的异构级别生成客户
        self.client_cmp = gen_client_cmp(self.client_num, self.heterogeneous_strategy)
        self.part_array = part_array
        self.part_array_num = len(self.part_array)
        self.server_time = 0
        self.K = K
        self.device = device
        self.open_client_local_test = open_client_local_test
        self.mat_size = mat_size
        self.mat_name = mat_name
        self.wmasks_dict = get_local_wmasks_new(
            net_glob, part_array, mat_name, device
        )  # 这个是torch张量类型，也无法用pickle保存
        self.test_loader = DataLoader(
            data.test_dataset, batch_size=args.local_bs, shuffle=True
        )
        self.iter_num = 0
        self.stop_time = stop_time

        self.delay_ema = np.ones(self.part_array_num, dtype=np.float32)  # 每个分区的时间EMA
        self.staleness_alpha = float(getattr(self.args, "staleness_alpha", 0.1))  # EMA平滑系数
        self.staleness_mode  = str(getattr(self.args, "staleness_mode", "inv"))    # inv | sqrt | exp | none
        self.staleness_min   = float(getattr(self.args, "staleness_min", 0.2))     # 权重下限
        self.agg_lr          = float(getattr(self.args, "agg_lr", 5.0))            # 聚合学习率

        self.clients.set_client_initial_time(self.server_time)
        self.client_train_time = self.get_cmp_array()
        self.partition_percentage_use_num = np.zeros(self.part_array_num)
        self.train_info = {
            "client_train_num": [0 for _ in range(self.client_num)],
            "neural_train_num": [0 for _ in range(self.part_array_num)],
        }
        self.dic = {
            "client_num": self.client_num,
            "part_array": self.part_array,
            "client_cmp": self.client_cmp,
            "K": self.K,
        }
        if self.open_client_local_test:
            self.train_info["client_train_acc"] = [[] for _ in range(self.client_num)]
            self.train_info["client_train_loss"] = [[] for _ in range(self.client_num)]
        self.neuron_allocated_time = [0 for _ in range(self.part_array_num)]

    def compute_staleness(self, update: "UpdateModel") -> float:
        """按分区自适应归一化的陈旧性权重，范围 [staleness_min, 1]"""
        idx = int(update.target_neuron_idx)
        # 实际延迟（秒）
        delay = max(0.0, float(update.update_time - update.start_train_time))
        # 更新该分区的耗时EMA
        tau = float(self.delay_ema[idx])
        tau = (1.0 - self.staleness_alpha) * tau + self.staleness_alpha * max(delay, 1e-6)
        self.delay_ema[idx] = tau
        # 归一化延迟
        d_norm = delay / max(tau, 1e-6)
        # 选择衰减形式
        if self.staleness_mode == "sqrt":
            w = 1.0 / math.sqrt(1.0 + d_norm)
        elif self.staleness_mode == "exp":
            w = math.exp(-d_norm)
        elif self.staleness_mode == "none":
            w = 1.0
        else:  # "inv"
            w = 1.0 / (1.0 + d_norm)
        # 下限裁剪
        w = max(self.staleness_min, min(1.0, w))
        return w

    def get_dataloaders(self, data: Data):
        dataloader_lst = []
        for dataset in data.train_datas:
            dataloader_lst.append(
                DataLoader(dataset, batch_size=self.args.local_bs, shuffle=True)
            )
        return dataloader_lst

    def get_cmp_array(self):
        client_train_time = np.zeros((self.client_num, self.part_array_num))
        for i in range(self.client_num):
            for j in range(self.part_array_num):
                client_train_time[i, j] = (self.part_array[j] / 100) / self.client_cmp[
                    i
                ]
        return client_train_time

    def train(
        self,
        epochs: int,
        log,
        data_file,
        param_file,
        select_submodel_type=0,
        lr_update_strategy=None,
    ):
        self.net_glob.to(self.device)
        if select_submodel_type == 4:
            self.train_info = self.train_avg(epochs, log, data_file)
            return self.train_info
        for epoch in range(epochs):
            self.iter_num = epoch
            while self.clients.relax_list[-1].current_time <= self.server_time:
                client: Client = self.clients.relax_list.pop()
                lr = (
                    lr_update_strategy(
                        self.train_info["client_train_num"][client.client_id]
                    )
                    if lr_update_strategy
                    else self.args.lr
                )
                self.train_info["client_train_num"][client.client_id] += 1
                client.current_time = self.server_time
                # 获得训练神经区域的ID
                target_neuron_idx = self.get_target_neuron_idx(
                    client.client_id,
                    self.client_train_time,
                    self.partition_percentage_use_num,
                    select_submodel_type,
                    self.server_time,
                    self.neuron_allocated_time,
                )

                # 用于记录训练神经元部分的信息
                self.train_info["neural_train_num"][target_neuron_idx] += 1

                # 训练的神经元部分 +1
                self.partition_percentage_use_num[target_neuron_idx] += 1
                client.model_idx = target_neuron_idx
                part_neural_region: nn.Module = copy.deepcopy(self.net_glob)
                mask = get_rolling_submodel_masks(
                    self.net_glob,
                    self.part_array[target_neuron_idx],
                    self.train_info["neural_train_num"][target_neuron_idx],
                    self.mat_name,
                )
                apply_rolling_mask_to_net(part_neural_region, mask)

                if self.open_client_local_test:
                    acc, loss = test_img(
                        part_neural_region,
                        self.data.test_dataset,
                        self.args.local_bs,
                        self.args.device,
                    )
                    print(
                        f"client_id: {client.client_id}, idx: {target_neuron_idx}, 开始精度: {acc}, loss: {loss}"
                    )

                # 模型开始训练
                self.args.lr = lr
                local = LocalUpdate(self.args, self.dataloader_lst[client.client_id])
                start_train_time = time.time()
                _, loss = local.train(
                    net=part_neural_region,
                    mask=self.wmasks_dict,
                    target_neuron_idx=target_neuron_idx,
                )
                train_time = time.time() - start_train_time
                # 计算实际的训练时间，这个计算方式放入方法中，根据后记需求更改
                apply_rolling_mask_to_net(part_neural_region, mask)
                real_train_time = self.get_real_train_time(
                    train_time, target_neuron_idx, client.client_id
                )

                if self.open_client_local_test:
                    acc, loss = test_img(
                        part_neural_region,
                        self.data.test_dataset,
                        self.args.local_bs,
                        self.args.device,
                    )
                    print(
                        f"client_id: {client.client_id}, 结束精度: {acc}, loss: {loss}"
                    )

                # 训练完成, 开始聚合
                update_model = UpdateModel()
                update_model.start_train_time = client.current_time
                client.current_time = client.current_time + real_train_time
                self.neuron_allocated_time[target_neuron_idx] = max(
                    self.neuron_allocated_time[target_neuron_idx], client.current_time
                )
                update_model.train_client_id = client.client_id
                update_model.target_neuron_idx = target_neuron_idx
                update_model.w, update_model.loss, update_model.update_time = (
                    None,
                    loss,
                    client.current_time,
                )
                with torch.no_grad():
                    for name, param in part_neural_region.named_parameters():
                        param.data.sub_(self.net_glob.state_dict()[name])
                    apply_rolling_mask_to_net(part_neural_region, mask)
                    update_model.new_update = part_neural_region.state_dict()
                # 客户端把更新发送给服务器
                self.clients.update_list.add(update_model)
                self.clients.relax_list.add(client)
            lately_update = self.clients.update_list.pop()
            self.aggregate(lately_update)
            # 更新服务器时间
            self.server_time = lately_update.update_time
            # 测试服务器精度
            acc, loss = test_img_loader(
                self.net_glob, self.test_loader, self.args.local_bs, self.args.device
            )
            if data_file is not None:
                save_file_to_json(
                    {
                        "server_time": self.server_time,
                        "acc": float(acc),
                        "loss": float(loss),
                        "epoch": epoch,
                        "client_train_num": self.train_info["client_train_num"],
                        "neural_train_num": self.train_info["neural_train_num"],
                    },
                    data_file,
                )
            log.print(
                f"epoch: {epoch}, server_time: {self.server_time}, acc: {acc}, loss: {loss}"
            )
            if self.server_time > self.stop_time:
                log.print(f"stop iter, epoch: {epoch}, server_time: {self.server_time}")
                break
        return self.train_info

    def train_avg(self, epochs: int, log: MyLog, data_file):
        # self.train_init()
        client_train_time = self.get_cmp_array()
        partition_percentage_use_num = np.zeros(self.part_array_num)
        train_info = {
            "client_train_num": [0 for _ in range(self.client_num)],
            "neural_train_num": [0 for _ in range(self.part_array_num)],
        }
        dic = {
            "client_num": self.client_num,
            "part_array": self.part_array,
            "cilent_cmp": self.client_cmp,
            "K": self.K,
        }
        if data_file is not None:
            save_file_to_json(dic, data_file)
        if self.open_client_local_test:
            train_info["client_train_acc"] = [[] for _ in range(self.client_num)]
            train_info["client_train_loss"] = [[] for _ in range(self.client_num)]
        neuron_allocated_time = [0 for _ in range(self.part_array_num)]
        self.server_time = 0
        for epoch in range(epochs):
            longest_train_time = 0
            glob_update = None
            for idx in range(self.client_num):
                target_neuron_idx = self.get_target_neuron_idx(
                    idx,
                    client_train_time,
                    partition_percentage_use_num,
                    0,
                    self.server_time,
                    neuron_allocated_time,
                )
                train_info["neural_train_num"][target_neuron_idx] += 1
                partition_percentage_use_num[target_neuron_idx] += 1
                part_neural_region: nn.Module = copy.deepcopy(self.net_glob)
                mask_param = get_sub_paras(
                    part_neural_region.state_dict(), self.wmasks_dict, target_neuron_idx
                )
                part_neural_region.load_state_dict(mask_param)

                local = LocalUpdate(self.args, self.dataloader_lst[idx])

                start_train_time = time.time()
                w, loss = local.train(
                    net=copy.deepcopy(part_neural_region).to(self.device),
                    mask=self.wmasks_dict,
                    target_neuron_idx=target_neuron_idx,
                )
                train_time = time.time() - start_train_time
                real_train_time = self.get_real_train_time(
                    train_time, target_neuron_idx, idx
                )
                longest_train_time = max(longest_train_time, real_train_time)
                update = part_neural_region.state_dict()
                weight = 0.1
                with torch.no_grad():
                    for name, param in update.items():
                        update[name] = w[name] - update[name]
                        update[name] *= weight
                if glob_update is None:
                    glob_update = update
                with torch.no_grad():
                    for name, param in update.items():
                        glob_update[name] += update[name]
            # 全局聚合
            server_param = self.net_glob.state_dict()
            for name, param in server_param.items():
                server_param[name] += glob_update[name]
            self.net_glob.load_state_dict(server_param)
            # 更新全局时间
            self.server_time += longest_train_time
            # 测试全局模型
            acc, loss = test_img(
                self.net_glob,
                self.data.test_dataset,
                self.args.local_bs,
                self.args.device,
            )
            if data_file is not None:
                save_file_to_json(
                    {
                        "server_time": self.server_time,
                        "acc": float(acc),
                        "loss": float(loss),
                        "epoch": epoch,
                        "client_train_num": train_info["client_train_num"],
                        "neural_train_num": train_info["neural_train_num"],
                    },
                    data_file,
                )
            log.print(
                f"epoch: {epoch}, server_time: {self.server_time}, acc: {acc}, loss: {loss}"
            )
            if self.server_time > self.stop_time:
                log.print(f"stop iter, epoch: {epoch}, server_time: {self.server_time}")
                break
        return train_info

    def aggregate(self, update: UpdateModel):
        update_param = update.new_update
        # 根据模型聚合参数
        # staleness = get_staleness(update)  # 陈旧性
        staleness_w = self.compute_staleness(update)
        data_proportion = len(self.data.train_datas[update.train_client_id]) / len(
            self.data.train_dataset
        )
        scale = self.agg_lr * data_proportion * staleness_w
        print(
            f"client_id: {update.train_client_id}, target_neuron_idx: {update.target_neuron_idx}, "
            f"delay={update.update_time - update.start_train_time:.3f}s, "
            f"staleness_w={staleness_w:.4f}, data_prop={data_proportion:.4f}, scale={scale:.6f}"
        )
        with torch.no_grad():
            server_param = self.net_glob.state_dict()
            for name, param in server_param.items():
                param.add_(update_param[name] * scale)

    def get_real_train_time(
        self, train_time: float, target_neuron_idx: int, client_id: int
    ):
        return (
            train_time
            * (self.part_array[target_neuron_idx] / 100)
            / self.client_cmp[client_id]
        )

    def get_target_neuron_idx(
        self,
        client_id,
        client_train_time,
        partition_percentage_use_num,
        select_submodel_type,
        server_time,
        neuron_allocated_time,
    ):
        target_neuron_idx = 0
        if select_submodel_type == 0:
            for i in range(1, self.part_array_num):
                if client_train_time[client_id, i] <= self.K:
                    if (
                        partition_percentage_use_num[target_neuron_idx]
                        > partition_percentage_use_num[i]
                    ):
                        target_neuron_idx = i
        elif select_submodel_type == 1:
            # print("随机选择")
            target_neuron_idx = random.randint(0, self.part_array_num - 1)
        elif select_submodel_type == 2:
            # print("选择训练次数最少")
            for i in range(1, self.part_array_num):
                if (
                    partition_percentage_use_num[target_neuron_idx]
                    > partition_percentage_use_num[i]
                ):
                    target_neuron_idx = i
        else:
            raise Exception(
                f"无法识别子模型选择类型, select_sub_model: {select_submodel_type}"
            )
        return target_neuron_idx


class MyRamFedAvg:
    def __init__(
        self,
        client_num: int,
        net_glob: nn.Module,
        heterogeneous_strategy: dict,
        part_array: list,
        K: int,
        args,
        device,
        data: Data,
        mat_size,
        mat_name,
        open_client_local_test=False,
    ):
        self.data = data
        self.client_num = client_num
        # self.clients = Clients(client_num)
        self.net_glob = net_glob
        self.heterogeneous_strategy = heterogeneous_strategy
        # 根据指定用户数量和指定的异构级别生成客户
        self.client_cmp = gen_client_cmp(self.client_num, self.heterogeneous_strategy)
        self.part_array = part_array
        self.part_array_num = len(self.part_array)
        self.server_time = 0
        self.K = K
        self.args = args
        self.device = device
        self.open_client_local_test = open_client_local_test
        self.mat_size = mat_size
        self.mat_name = mat_name
        # self.wmasks_dict, self.opp_wmasks_dict = get_local_wmasks(net_glob, part_array, mat_size, device)
        self.wmasks_dict = get_local_wmasks_new(net_glob, part_array, mat_name)


if __name__ == "__main__":

    from models.Model import get_model
    from utils.tool import heterogeneous_strategy_dict
    from utils.options import args_parser

    use_model = "resnet"
    use_data = "tinyimagenet"
    client_num = 10
    args = args_parser()

    client_cmp = args.client_cmp
    part_array_num = args.part_array
    select_submodel_type = args.select_submodel_type

    part_array = {
        1: [100],
        2: [50, 100],
        3: [30, 60, 100],
        4: [25, 50, 75, 100],
        5: [20, 40, 60, 80, 100],
    }

    mat_name = {
        "mlp": {"mnist": ["layer_hidden.weight", "layer_hidden.bias"]},
        "cnn": {
            "mnist": [
                "conv2.weight",
                "conv2.bias",
                "conv3.weight",
                "conv3.bias",
                "fc1.weight",
                "fc1.bias",
                "fc2.weight",
                "fc2.bias",
            ],
            "cifar10": [
                "conv2.weight",
                "conv2.bias",
                "conv3.weight",
                "conv3.bias",
                "fc1.weight",
                "fc1.bias",
                "fc2.weight",
                "fc2.bias",
            ],
        },
        "resnet": {
            "tinyimagenet": [  # 推荐：layer3+layer4 的 conv3 与对应GN；以及 0号块的 downsample
                # layer3
                "layer3.0.conv3.weight",
                "layer3.0.gn3.weight",
                "layer3.0.gn3.bias",
                "layer3.0.downsample.0.weight",
                "layer3.0.downsample.1.weight",
                "layer3.0.downsample.1.bias",
                "layer3.1.conv3.weight",
                "layer3.1.gn3.weight",
                "layer3.1.gn3.bias",
                "layer3.2.conv3.weight",
                "layer3.2.gn3.weight",
                "layer3.2.gn3.bias",
                "layer3.3.conv3.weight",
                "layer3.3.gn3.weight",
                "layer3.3.gn3.bias",
                "layer3.4.conv3.weight",
                "layer3.4.gn3.weight",
                "layer3.4.gn3.bias",
                "layer3.5.conv3.weight",
                "layer3.5.gn3.weight",
                "layer3.5.gn3.bias",
                # layer4
                "layer4.0.conv3.weight",
                "layer4.0.gn3.weight",
                "layer4.0.gn3.bias",
                "layer4.0.downsample.0.weight",
                "layer4.0.downsample.1.weight",
                "layer4.0.downsample.1.bias",
                "layer4.1.conv3.weight",
                "layer4.1.gn3.weight",
                "layer4.1.gn3.bias",
                "layer4.2.conv3.weight",
                "layer4.2.gn3.weight",
                "layer4.2.gn3.bias",
            ],
        },
    }

    global_net = get_model(use_data, use_model)
    fed_data = FederatedDataset(use_data, client_num, ratios=[0.1] * client_num, is_iid=False, alpha=0.5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.lr = 0.0005
    args.local_bs = 128
    args.local_ep = 10
    args.verbose = False
    args.epochs = 5000


    file_name = f"./v_25_7_28/log_file/abl-tinyimagenet/MyRamFed_{use_model}_{use_data}_iid_0d0005_{client_num}_{part_array_num}_{client_cmp}_{select_submodel_type}.out"

    args.getK = False
    args.K = 0.75

    ram_fed = MyRamFed(
        client_num=client_num,
        net_glob=global_net,
        heterogeneous_strategy=heterogeneous_strategy_dict[client_cmp],
        part_array=part_array[part_array_num],
        K=args.K,
        args=args,
        device=device,
        data=fed_data,
        mat_size=None,
        mat_name=mat_name[use_model][use_data],
        open_client_local_test=True,
        stop_time=200,
    )

    # train_info = ram_fed.train(args.epochs)
    if args.getK:
        print(ram_fed.get_cmp_array())      
    else:
        if args.K < 0:
            raise Exception("K值异常")
        train_info = ram_fed.train(
            args.epochs, MyLog(file_name), None, None, select_submodel_type=select_submodel_type
        )
