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
from models.Model import get_model  # 假設 get_model 可以返回帶有可學習步長的模型
from models.FederatedData import FederatedDataset
from torch.cuda import amp as torch_amp

# <--- NEFL CHANGE: MASK_LAYERS 不再是核心，因為縮放更靈活，但我們保留它用於寬度遮罩
# 主要的縮放邏輯將在 get_nefl_submodel 中處理。
MASK_LAYERS = {
    "mlp": {
        "mnist": ["layer_hidden.weight", "layer_hidden.bias"]
    },
    "cnn": {
        "cifar10": [
            "conv2.weight", "conv2.bias",
            "conv3.weight", "conv3.bias",
            "fc1.weight", "fc1.bias", 
            "fc2.weight", "fc2.bias"
        ]
    },
    "resnet": {
        "cifar100": [
            "layer3.0.conv1.weight", "layer3.0.gn1.weight", "layer3.0.gn1.bias",
            "layer3.0.conv2.weight", "layer3.0.gn2.weight", "layer3.0.gn2.bias",
            "layer3.1.conv1.weight", "layer3.1.gn1.weight", "layer3.1.gn1.bias",
            "layer3.1.conv2.weight", "layer3.1.gn2.weight", "layer3.1.gn2.bias", 
            "layer4.0.conv1.weight", "layer4.0.gn1.weight", "layer4.0.gn1.bias",
            "layer4.0.conv2.weight", "layer4.0.gn2.weight", "layer4.0.gn2.bias",
            "layer4.1.conv1.weight", "layer4.1.gn1.weight", "layer4.1.gn1.bias",
            "layer4.1.conv2.weight", "layer4.1.gn2.weight", "layer4.1.gn2.bias"
        ]
    }
}

# <--- NEFL CHANGE: 引入不一致性參數的定義
# 根據 NeFL 論文，BN 層和可學習步長 s 是不一致的。
INCONSISTENT_PARAMS = ["bn", "step_size"]


def is_inconsistent_param(name: str) -> bool:
    """檢查一個參數是否屬於不一致性參數。"""
    return any(key in name for key in INCONSISTENT_PARAMS)


def get_width_mask(param: torch.Tensor, width_scale: float):
    """生成寬度縮放的遮罩。"""
    if width_scale >= 1.0:
        return torch.ones_like(param)

    # 對於權重（通常是4D或2D），我們對輸出通道（dim=0）進行剪枝
    # 對於偏置（通常是1D），我們也對其進行剪枝
    if param.dim() > 0:
        K = param.shape[0]
        keep = int(np.ceil(K * width_scale))
        mask = torch.zeros_like(param)

        # 創建一個索引來選擇要保留的部分
        indices = torch.arange(keep)

        if param.dim() == 4:  # Conv weight
            mask[indices, :, :, :] = 1
        elif param.dim() == 2:  # FC weight
            mask[indices, :] = 1
        elif param.dim() == 1:  # Bias or BN params
            mask[indices] = 1
        else:
            mask.fill_(1)  # 如果維度未知，則保留所有
        return mask
    return torch.ones_like(param)


def apply_masks_to_net(net: nn.Module, masks: dict):
    """將遮罩應用於網路的梯度或參數。"""
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                param.data.mul_(masks[name].to(param.device))


def get_model_blocks(model, model_name, dataset_name):
    """根据模型类型和数据集获取可以进行深度缩放的块"""
    all_blocks = []

    if dataset_name == "mnist" and model_name == "mlp":
        # MLP模型：隐藏层可以被跳过
        for name, module in model.named_children():
            if "layer_hidden" in name or "fc" in name:
                all_blocks.append(name)

    elif dataset_name == "cifar10" and model_name == "cnn":
        # CNN模型：卷积层和全连接层分组
        conv_blocks = []
        fc_blocks = []

        for name, module in model.named_children():
            if name.startswith("conv"):
                conv_blocks.append(name)
            elif name.startswith("fc"):
                fc_blocks.append(name)

        # 按照从后往前的顺序，这样可以保留前面的基础特征
        all_blocks = conv_blocks + fc_blocks

    elif dataset_name == "cifar100" and model_name == "resnet":
        # ResNet模型：layer块结构
        for name, module in model.named_children():
            if name.startswith("layer"):  # layer1, layer2, layer3, layer4
                all_blocks.append(name)

    return all_blocks


def apply_depth_scaling(submodel, depth_scale, model_name, dataset_name):
    """应用深度缩放，冻结被跳过的层"""
    all_blocks = get_model_blocks(submodel, model_name, dataset_name)

    if not all_blocks:
        print(f"警告：{model_name}-{dataset_name} 未找到可缩放的块")
        return []

    # 计算要保留的块数量（至少保留1个）
    num_blocks_to_keep = max(1, int(np.ceil(len(all_blocks) * depth_scale)))

    if dataset_name == "cifar10" and model_name == "cnn":
        # 对于CNN，保留前面的卷积层和部分全连接层
        blocks_to_keep = all_blocks[:num_blocks_to_keep]
    else:
        # 对于MLP和ResNet，从前往后保留
        blocks_to_keep = all_blocks[:num_blocks_to_keep]

    print(
        f"深度缩放 {model_name}-{dataset_name}: 保留 {len(blocks_to_keep)}/{len(all_blocks)} 个块：{blocks_to_keep}"
    )

    # 冻结不需要的块
    frozen_params = []
    for name, param in submodel.named_parameters():
        should_freeze = False

        # 检查参数是否属于被跳过的块
        for block in all_blocks:
            if block in name and block not in blocks_to_keep:
                should_freeze = True
                break

        if should_freeze:
            param.requires_grad = False
            frozen_params.append(name)

    if frozen_params:
        print(f"冻结参数: {frozen_params}")

    return blocks_to_keep


def get_nefl_submodel(
    global_net: nn.Module,
    width_scale: float,
    depth_scale: float,
    model_name: str,
    dataset_name: str,
):
    """
    根据宽度和深度缩放比例，从全局模型创建一个子模型实例
    """
    submodel = copy.deepcopy(global_net)
    masks = {}

    # 1. 深度缩放：根据模型类型应用不同的策略
    blocks_to_keep = apply_depth_scaling(submodel, depth_scale, model_name, dataset_name)

    # 2. 宽度缩放：只对未被冻结的层进行宽度剪枝
    with torch.no_grad():
        for name, param in submodel.named_parameters():
            # 跳过被冻结的参数
            if not param.requires_grad:
                continue

            # 只对权重和偏置进行宽度缩放
            if "weight" not in name and "bias" not in name:
                continue

            # 获取需要遮罩的层
            layers_to_mask = get_maskable_layers(model_name, dataset_name)
            
            if name in layers_to_mask:
                mask = get_width_mask(param, width_scale)
                masks[name] = mask
                param.data.mul_(mask)

    return submodel, masks

def get_maskable_layers(model_name: str, dataset_name: str):
    """获取需要进行宽度缩放的层"""
    maskable_layers = {
        "mlp": {
            "mnist": ["layer_hidden.weight", "layer_hidden.bias"]
        },
        "cnn": {
            "cifar10": [
                "conv2.weight", "conv2.bias",
                "conv3.weight", "conv3.bias", 
                "fc1.weight", "fc1.bias",
                "fc2.weight", "fc2.bias"
            ]
        },
        "resnet": {
            "cifar100": [
                "layer3.0.conv1.weight", "layer3.0.gn1.weight", "layer3.0.gn1.bias",
                "layer3.0.conv2.weight", "layer3.0.gn2.weight", "layer3.0.gn2.bias",
                "layer3.1.conv1.weight", "layer3.1.gn1.weight", "layer3.1.gn1.bias", 
                "layer3.1.conv2.weight", "layer3.1.gn2.weight", "layer3.1.gn2.bias",
                "layer4.0.conv1.weight", "layer4.0.gn1.weight", "layer4.0.gn1.bias",
                "layer4.0.conv2.weight", "layer4.0.gn2.weight", "layer4.0.gn2.bias",
                "layer4.1.conv1.weight", "layer4.1.gn1.weight", "layer4.1.gn1.bias",
                "layer4.1.conv2.weight", "layer4.1.gn2.weight", "layer4.1.gn2.bias"
            ]
        }
    }

    return maskable_layers.get(model_name, {}).get(dataset_name, [])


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

    def _build_optimizer(self, net: nn.Module, lr: float):
        params = filter(lambda p: p.requires_grad, net.parameters())
        if self.optimizer_name == "adamw":
            return torch.optim.AdamW(
                params, lr=lr, weight_decay=self.weight_decay, betas=(0.9, 0.999)
            )
        elif self.optimizer_name == "adam":
            return torch.optim.Adam(
                params, lr=lr, weight_decay=self.weight_decay, betas=(0.9, 0.999)
            )
        else:  # sgd
            return torch.optim.SGD(
                params, lr=lr, momentum=0.9, weight_decay=self.weight_decay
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

    # 子模型 + 宽度遮罩训练（与原函数签名一致）
    def train(self, net: nn.Module, width_masks: dict, lr=None):
        net.train()
        # 记录哪些参数参与训练（兼容 NeFL 的“只聚合被训练过的参数”）
        param_training_status = {
            name: p.requires_grad for name, p in net.named_parameters()
        }

        effective_lr = float(lr if lr is not None else self.learning_rate)
        optimizer = self._build_optimizer(net, lr=effective_lr)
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
                    # 保留原始 NeFL 的梯度裁剪
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        filter(lambda p: p.requires_grad, net.parameters()), 1.0
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits = net(images)
                    loss = self.loss_func(logits, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        filter(lambda p: p.requires_grad, net.parameters()), 1.0
                    )
                    optimizer.step()

                # —— 与 NeFL 原有逻辑一致：每步后再次施加宽度遮罩，保持剪枝通道为0 ——
                apply_masks_to_net(net, width_masks)

                if self.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local e{e}] step {batch_idx}  LR={optimizer.param_groups[0]['lr']:.6e}  Loss={loss.item():.4f}"
                    )

                batch_loss.append(loss.item())

            scheduler.step()
            if batch_loss:
                epoch_loss.append(sum(batch_loss) / len(batch_loss))

        optimizer.zero_grad(set_to_none=True)
        return (
            net.state_dict(),
            (sum(epoch_loss) / len(epoch_loss) if epoch_loss else 0.0),
            param_training_status,
        )


class NeFL:  # <--- NEFL CHANGE: Class name

    def __init__(
        self,
        client_num: int,
        client_rate: float,
        submodel_configs: Dict[int, Dict[str, float]],
        client_capabilities: list[
            int
        ],  # e.g., [1, 2, 3, 1, ...] indicates max submodel index for each client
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
        self.submodel_configs = submodel_configs
        self.client_capabilities = client_capabilities  # 最大可支持的子模型索引
        self.server_time = 0.0
        self.stop_time = stop_time
        # --- NEW: 与 MyRamFed / Rolex 对齐 ---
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
        locals_map:dict[int, LocalUpdate] = {}
        for epoch in range(epochs):
            lr = lr_update_strategy(epoch) if lr_update_strategy else self.learning_rate
            print(f"Epoch {epoch}/{epochs}")
            selected_clients_id = random.sample(
                range(self.client_num), k=int(self.client_num * self.client_rate)
            )

            # <--- NEFL CHANGE: 儲存 (state_dict, submodel_index)
            client_updates = []
            longest_comp_time = 0.0

            for client_id in selected_clients_id:
                if client_id not in locals_map:
                    locals_map[client_id] = LocalUpdate(
                        learning_rate=self.learning_rate,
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
                # 根據客戶端能力選擇一個子模型
                max_submodel_idx = self.client_capabilities[client_id]
                possible_submodels = [
                    idx
                    for idx in self.submodel_configs.keys()
                    if idx <= max_submodel_idx
                ]
                selected_submodel_idx = random.choice(possible_submodels)
                config = self.submodel_configs[selected_submodel_idx]
                width_scale, depth_scale = config["width_scale"], config["depth_scale"]

                # 創建子模型
                client_net, width_masks = get_nefl_submodel(
                    self.global_net,
                    width_scale,
                    depth_scale,
                    self.model_name,
                    self.dataset_name,
                )

                print(
                    f"  客户端 {client_id} (能力: {max_submodel_idx}, 選擇: {selected_submodel_idx} - W:{width_scale}, D:{depth_scale}) 開始訓練"
                )
                start = time.time()
                updated_state_dict, loss, param_training_status = locals_map[client_id].train(
                    net=client_net, width_masks=width_masks, lr=lr
                )

                run_time = time.time() - start

                # 這裡的 real_time 計算需要調整，因為 p 不再是單一維度
                # 簡化處理，假設時間與參數數量成正比
                p_approx = width_scale * depth_scale  # 粗略估計
                real_time = self.get_real_time(run_time, client_id, p_approx)
                longest_comp_time = max(longest_comp_time, real_time)

                client_updates.append(
                    (updated_state_dict, selected_submodel_idx, param_training_status)
                )

            # <--- NEFL CHANGE: 使用 NeFL 的聚合方法
            self.aggregate_updates(client_updates)

            self.server_time += longest_comp_time
            acc, loss = test_img(
                self.global_net, test_data, self.batch_size, self.device
            )
            if data_file is not None:
                save_file_to_json(
                    {
                        "epoch": epoch,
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

    # <--- NEFL CHANGE: 完全重寫聚合函數以實現 ParamAvg (NeFL論文 Algorithm 2)
    # 聚合端仅平均训练过的参数
    def aggregate_updates(self, client_updates):
        # client_updates: List[(state_dict, submodel_idx, training_status)]
        global_sd = self.global_net.state_dict()
        new_sd = {k: v.clone() for k, v in global_sd.items()}
        with torch.no_grad():
            for name in global_sd.keys():
                collected = []
                for state_dict, _, train_stat in client_updates:
                    if train_stat.get(name, False) and name in state_dict:
                        collected.append(state_dict[name].cpu())
                if collected:
                    new_sd[name].copy_(torch.stack(collected).mean(0))
        self.global_net.load_state_dict(new_sd)

    def get_real_time(self, run_time: float, client_id: int, p_approx: float) -> float:
        """計算實際的時間消耗，考慮到客戶端的計算能力和模型大小。"""
        # NeFL 論文未詳細說明時間模型，此處沿用 FJORD 的簡化模型
        return (
            run_time
            / self.client_comp[client_id]
            # * (1 / p_approx if p_approx > 0 else 1)
            * p_approx
        )


if __name__ == "__main__":
    
    import sys
    
    if sys.argv and len(sys.argv) > 1:
        sys.argv[1] = 'non-iid'
        is_iid = False
        alpha = 0.5
        log_path = "NeFL_non-iid.log"
    else:
        is_iid = True
        alpha = None
        log_path = "NeFL_iid.log"
    
    client_num = 100
    client_rate = 0.04
    dataset_name = "tinyimagenet"
    model_name = "resnet"  # 假設 'cnn' 模型在 get_model 中可以被構建成 ResNet-like

    # <--- NEFL CHANGE: 定義子模型配置
    # NeFL 允許寬度和深度自由組合 [cite: 909]
    submodel_configs = {
        1: {"width_scale": 0.25, "depth_scale": 1.0},
        2: {"width_scale": 0.5, "depth_scale": 1.0},
        3: {"width_scale": 0.75, "depth_scale": 1.0},
        4: {"width_scale": 1.0, "depth_scale": 1.0},
    }
    # 為每個客戶端隨機分配一個最大能力等級
    client_capabilities = random.choices(list(submodel_configs.keys()), k=client_num)
    client_comp = []
    for client_cap in client_capabilities:
        if client_cap == 1:
            client_comp.append(1.0)
        elif client_cap == 2:
            client_comp.append(3.0)
        elif client_cap == 3:
            client_comp.append(4.0)
        elif client_cap == 4:
            client_comp.append(5.0)
        else:
            raise RuntimeError(f"Unknown client capability: {client_cap}")

    # 根據能力分配計算資源 (簡化)
    client_comp = [cap * 1.0 for cap in client_capabilities]

    learning_rate = 0.001
    local_ep = 5
    momentum = 0.9
    batch_size = 128
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fed_data = FederatedDataset(dataset_name, 100, ratios=[0.25] * 100, is_iid=is_iid, alpha=alpha)
    global_net = get_model(data_name=dataset_name, model_name=model_name)
    global_net.to(device)

    # 創建 NeFL 實例
    nefl = NeFL(
        client_num=client_num,
        client_rate=client_rate,
        submodel_configs=submodel_configs,
        client_capabilities=client_capabilities,
        global_net=global_net,
        client_comp=client_comp,
        dataset_name=dataset_name,
        model_name=model_name,
        learning_rate=0.0005,
        local_ep=10,
        momentum=0.9,
        batch_size=128,
        device=device,
        stop_time=500.0,
        # —— 关键的一致性开关 —— 
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,      # None→CUDA 上自动启用 AMP
        verbose=False,
    )
    print("Starting NeFL training...")
    nefl.train(
        100,
        train_datas=fed_data.train_datas,
        test_data=fed_data.test_dataset,
        log=MyLog(log_path),
    )
