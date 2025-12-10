import copy
import random
import time
from models.test import test_img
from utils.tool import MyLog, save_file_to_json
import torch
from torch import nn
from models.MyRamFed import gen_client_cmp
from torch.utils.data import DataLoader
from torch.cuda import amp as torch_amp  # NEW


def apply_mask_to_net(net: nn.Module, masks: dict, target_neuron_idx):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                # print(f"net device: {param.device}, mask device: {masks[name][target_neuron_idx].device}")
                param.data.mul_(masks[name][target_neuron_idx].to(param.device))


class ClientConfig:

    def __init__(
        self,
        lr,
        batch_size,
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
        self.local_ep = local_ep
        self.momentum = momentum
        self.device = device
        # --- NEW ---
        self.optimizer = optimizer.lower()
        self.weight_decay = float(weight_decay)
        self.label_smoothing = float(label_smoothing)
        self.warmup_local_epochs = int(warmup_local_epochs)
        self.eta_min_factor = float(eta_min_factor)
        self.use_amp = bool(use_amp) if use_amp is not None else (device.type == "cuda")
        self.verbose = bool(verbose)


class LocalUpdate(object):
    def __init__(self, args: ClientConfig, dataset=None):
        self.args = args
        self.loss_func = nn.CrossEntropyLoss(label_smoothing=self.args.label_smoothing)
        self.selected_clients = []
        self.ldr_train = DataLoader(
            dataset, batch_size=self.args.batch_size, shuffle=True
        )

    def _build_optimizer(self, net: nn.Module):
        params = net.parameters()
        if self.args.optimizer == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
                betas=(0.9, 0.999),
            )
        elif self.args.optimizer == "adam":
            return torch.optim.Adam(
                params,
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
                betas=(0.9, 0.999),
            )
        else:  # sgd
            return torch.optim.SGD(
                params,
                lr=self.args.lr,
                momentum=0.9,
                weight_decay=self.args.weight_decay,
            )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer):
        total_e = int(self.args.local_ep)
        warm_e = max(0, min(self.args.warmup_local_epochs, total_e))
        scheds, miles = [], []
        if warm_e > 0:
            scheds.append(
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warm_e
                )
            )
            miles.append(warm_e)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_e - warm_e),
            eta_min=self.args.lr * self.args.eta_min_factor,
        )
        return (
            torch.optim.lr_scheduler.SequentialLR(optimizer, scheds + [cosine], miles)
            if warm_e > 0
            else cosine
        )

    # === 与统一规范对齐：训练时可传入 wmasks + 目标分块索引，并在每步后重施 mask ===
    def train(
        self, net: nn.Module, wmasks: dict = None, target_neuron_idx: int | None = None
    ):
        net.train()
        optimizer = self._build_optimizer(net)
        scheduler = self._build_scheduler(optimizer)
        scaler = torch_amp.GradScaler(enabled=self.args.use_amp)

        epoch_loss = []
        for e in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(
                    self.args.device
                )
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

                # —— 关键：每步更新后再次施加当前子模型的 mask，保持被遮蔽权重为 0 ——
                if wmasks is not None and target_neuron_idx is not None:
                    apply_mask_to_net(net, wmasks, target_neuron_idx)

                if self.args.verbose and batch_idx % 10 == 0:
                    print(
                        f"[Local e{e}] step {batch_idx}  LR={optimizer.param_groups[0]['lr']:.6e}  Loss={loss.item():.4f}"
                    )

                batch_loss.append(loss.item())

            scheduler.step()
            epoch_loss.append(sum(batch_loss) / max(1, len(batch_loss)))

        optimizer.zero_grad(set_to_none=True)
        return net.state_dict(), sum(epoch_loss) / max(1, len(epoch_loss))


class RamFed:
    def __init__(self,
                 use_data,
                 use_model,
                 glob_net: nn.Module,
                 client_num: int,
                 heterogeneous_strategy: dict,
                 model_training_typep: str,
                 mat_size: dict,
                 mat_name,
                 epochs: int,
                 client_config: ClientConfig,
                 data_anls_path: str,
                 stop_time=1000):
        self.client_config = client_config
        self.mat_name = mat_name
        self.use_data = use_data
        self.use_model = use_model
        self.glob_net = glob_net
        self.glob_net.to(self.client_config.device)
        self.model_training_typep = model_training_typep
        self.mat_size = mat_size
        self.wmasks, self.opp_wmasks = self.get_local_masks(model_training_typep, mat_name)
        self.epochs = epochs
        self.client_num = client_num
        self.client_cmp = gen_client_cmp(client_num, heterogeneous_strategy)
        self.data_anls_path = data_anls_path
        self.stop_time = stop_time

    def train(self, train_datasets, test_dataset, my_log, data_file=None, lr_update_stratgey=None):
        dic = {
            'client_num': self.client_num,
            'use_model': self.use_model,
            'use_data': self.use_data,
            'client_cmp': self.client_cmp,
            'lr': self.client_config.lr,
            'train_type': self.model_training_typep
        }

        if data_file is not None:
            save_file_to_json(dic, data_file)

        server_time = 0
        client_data_num = [len(dataset) for dataset in train_datasets]
        data_sum = sum(client_data_num)

        for epoch in range(self.epochs):
            update = None
            longest_time = 0
            lr = lr_update_stratgey(epoch) if lr_update_stratgey else self.client_config.lr
            for client_id in range(self.client_num):
                if self.model_training_typep == 'L':
                    if epoch == 0:
                        # 训练全局模型
                        choice_w_mask_idx = -1
                    elif epoch % 10 == 0:
                        choice_w_mask_idx = 5
                    else:
                        choice_w_mask_idx = random.randint(0, 5)
                else:
                    raise Exception(f"无法识别model_training_typep: {self.model_training_typep}")
                client_model = self.get_sub_model(choice_w_mask_idx)
                self.client_config.lr = lr
                local = LocalUpdate(self.client_config, train_datasets[client_id])
                start = time.time()
                w, loss = local.train(client_model, self.wmasks, choice_w_mask_idx)
                real_train_time = self.get_real_train_time(time.time() - start, client_id)
                longest_time = max(real_train_time, longest_time)
                # w = self.filter_local_param(w, choice_w_mask_idx)
                weight = client_data_num[client_id] / data_sum
                with torch.no_grad():
                    for name, param in client_model.named_parameters():
                        param.data.sub_(self.glob_net.state_dict()[name])
                        param *= weight
                apply_mask_to_net(client_model, self.wmasks, choice_w_mask_idx)
                if client_id == 0:
                    update = client_model.state_dict()
                else:
                    with torch.no_grad():
                        for name, param in client_model.named_parameters():
                            update[name] += param
            server_param = self.glob_net.state_dict()
            with torch.no_grad():
                for name, param in update.items():
                    server_param[name] += update[name]
            self.glob_net.load_state_dict(server_param)
            server_time += longest_time
            acc, loss = test_img(self.glob_net, test_dataset, self.client_config.batch_size, self.client_config.device)
            my_log.print(f"epoch: {epoch}, server_time: {server_time}, acc: {float(acc)}, loss: {float(loss)}")
            dic = {
                'epoch': epoch,
                'server_time': server_time,
                'acc': float(acc),
                'loss': float(loss)
            }
            if data_file is not None:
                save_file_to_json(dic, data_file)
            if server_time > self.stop_time:
                my_log.print(f"stop iter, epoch: {epoch}, server_time: {server_time}")
                break

    def get_wrank(self, layer_name):
        return torch.argsort(self.glob_net.state_dict()[layer_name].view(-1))

    def get_local_masks(self, model_training_typep, mat_name):
        local_masks_dict, opp_local_masks_dict = {}, {}
        for layer_name in mat_name:
            shape = self.glob_net.state_dict()[layer_name].shape
            k_i = shape[0]
            local_masks = []
            opp_local_masks = []
            if model_training_typep == 'L':  # 把模型划分成6份，每份使用模型的50%
                # 这里应该返回6份划分好的mask，分别对应[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]
                # 把区间划分成四份，定位四个区间的位置
                loc_lst = [range(0, int(k_i / 4)), range(int(k_i / 4), int(k_i / 2)), range(int(k_i / 2), int(k_i * 3 / 4)), range(int(k_i * 3 / 4), k_i)]
                for i in range(0, 4):
                    for j in range(i + 1, 4):
                        mask = torch.zeros(shape, dtype=torch.float32)
                        mask[loc_lst[i]] = 1
                        mask[loc_lst[j]] = 1
                        opp_mask = torch.ones(shape, dtype=torch.float32)
                        opp_mask[loc_lst[i]] = 0
                        opp_mask[loc_lst[j]] = 0
                        mask.to(self.client_config.device)
                        opp_mask.to(self.client_config.device)
                        local_masks.append(mask)
                        opp_local_masks.append(opp_mask)
            else:
                raise Exception(f"无法识别model_training_typep: {model_training_typep}")
            local_masks_dict[layer_name] = local_masks
            opp_local_masks_dict[layer_name] = opp_local_masks
        return local_masks_dict, opp_local_masks_dict

    def get_sub_model(self, w_mask_idx):
        if w_mask_idx == -1:
            return copy.deepcopy(self.glob_net)
        w_local = copy.deepcopy(self.glob_net)
        apply_mask_to_net(w_local, self.wmasks, w_mask_idx)
        return w_local

    def filter_local_param(self, w, w_mask_idx):
        for layer_name in self.wmasks.keys():
            w[layer_name] *= self.wmasks[layer_name][w_mask_idx].to(self.client_config.device)
        return w

    def get_real_train_time(self, train_time, client_idx):
        return train_time * 0.5 / self.client_cmp[client_idx]  # 每个客户端都训练了一半的模型


if __name__ == "__main__":
    
    from models.Model import get_model, MAT_SIZE, MAT_NAME
    from models.FederatedData import FederatedDataset
    from utils.tool import heterogeneous_strategy_dict
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'non-iid':
        iid = False
        alpha = 0.5
        log_file = "RamFed-non-iid.log"
    else:
        iid = True
        alpha = 0.5
        log_file = "RamFed-iid.log"
    
    lr = 0.0005
    batch_size = 32
    local_ep = 5
    client_num = 4
    use_data = 'tinyimagenet'
    use_model = 'resnet'
    momentum = 0.5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net_glob = get_model(use_data, use_model)
    client_cmp = 3
    train_model_type = 'L'
    fed_data = FederatedDataset(use_data, client_num, ratios=[0.25] * client_num, is_iid=iid, alpha=alpha)
    
    client_config = ClientConfig(
        lr, batch_size, local_ep, momentum, device,
        optimizer="adamw",
        weight_decay=0.05,
        label_smoothing=0.1,
        warmup_local_epochs=1,
        eta_min_factor=0.1,
        use_amp=None,      # None 表示：CUDA 上自动开启 AMP
        verbose=False,
    )

    ram_fed = RamFed(
        use_data=use_data,
        use_model=use_model,
        glob_net=net_glob,
        client_num=client_num,
        heterogeneous_strategy=heterogeneous_strategy_dict[client_cmp],
        model_training_typep=train_model_type,
        mat_size=None,
        mat_name=MAT_NAME[use_model][use_data],
        epochs=1000,
        client_config=client_config,
        data_anls_path=None,
        stop_time=500
    )

    ram_fed.train(
        fed_data.train_datas, 
        fed_data.test_dataset, 
        my_log=MyLog(log_file)
        )
