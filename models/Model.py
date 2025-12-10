from models.Nets import MLP
from torch import nn
import torch
import torch.nn.functional as F
import torchvision

mat_size = {
    "mnist": (28 * 28, 200, 10),
    "cifar10": (32 * 32 * 3, 2048, 10),
    "cifar100": (32 * 32 * 3, 4096, 100),
}

# 用于神经网络分割时的模型分割参数，不同模型对于不同数据的分割策略
MLP_MAT_SIZE = {
    "mnist": {"layer_hidden.weight": (10, 200)},
    "cifar10": {"layer_hidden.weight": (10, 2048)},
    "cifar100": {"layer_hidden.weight": (100, 4096)},
    "tiny-imagenet": {"layer_hidden.weight": (10, 4096)},
}

CNN_MAT_SIZE = {
    "mnist": {
        "conv2.weight": (64, 32, 3, 3),
        "conv3.weight": (128, 64, 3, 3),
        "fc1.weight": (512, 2048),
        "fc2.weight": (256, 512),
    },
    "cifar10": {
        "conv2.weight": (64, 32, 3, 3),
        "conv3.weight": (128, 64, 3, 3),
        "fc1.weight": (512, 2048),
        "fc2.weight": (256, 512),
    },
    "cifar100": {
        "conv2.weight": (16, 6, 5, 5),
        "fc1.weight": (120, 16 * 5 * 5),
        "fc2.weight": (84, 120),
    },
}

MAT_SIZE = {
    "mlp": MLP_MAT_SIZE,
    "cnn": CNN_MAT_SIZE,
}

BETTER_CNN_MAT_SIZE = {
    "mnist": {
        "conv2.weight": (20, 10, 5, 5),
        "fc1.weight": (50, 320),
        "fc2.weight": (10, 50),
    },
    "cifar10": {"fc1.weight": (256, 2048)},
}

LENET_MAT_SIZE = {
    # 'mnist': {'conv2.weight': (20, 10, 5, 5), 'fc1.weight': (50, 320), 'fc2.weight': (10, 50)},
    # 'cifar10': {'conv2.weight': (16, 6, 5, 5), 'fc1.weight': (120, 16 * 5 * 5), 'fc2.weight': (84, 120)},
    # 'cifar100': {'conv2.weight': (16, 6, 5, 5), 'fc1.weight': (120, 16 * 5 * 5), 'fc2.weight': (84, 120)},
    "tiny-imagenet": {
        "conv2.weight": (32, 32, 3, 3),
        "conv3.weight": (64, 32, 3, 3),
        "conv4.weight": (64, 64, 3, 3),
        "conv5.weight": (128, 64, 3, 3),
        "conv6.weight": (128, 128, 3, 3),
        "bn32.weight": (32,),
        "bn64.weight": (64,),
        "bn128.weight": (128,),
        "fc1.weight": (382, 128 * 8 * 8),
        "fc2.weight": (192, 382),
    }
}

RESNET_CUT_LAYER_NAMES = [
    "conv1.weight",
    # 'bn1.weight',
    # 'bn1.bias',
    # 'bn1.running_mean',
    # 'bn1.running_var',
    "layer1.0.conv1.weight",
    # 'layer1.0.bn1.weight',
    # 'layer1.0.bn1.bias',
    # 'layer1.0.bn1.running_mean',
    # 'layer1.0.bn1.running_var',
    "layer1.0.conv2.weight",
    # 'layer1.0.bn2.weight',
    # 'layer1.0.bn2.bias',
    # 'layer1.0.bn2.running_mean',
    # 'layer1.0.bn2.running_var',
    "layer1.1.conv1.weight",
    # 'layer1.1.bn1.weight',
    # 'layer1.1.bn1.bias',
    # 'layer1.1.bn1.running_mean',
    # 'layer1.1.bn1.running_var',
    "layer1.1.conv2.weight",
    # 'layer1.1.bn2.weight',
    # 'layer1.1.bn2.bias',
    # 'layer1.1.bn2.running_mean',
    # 'layer1.1.bn2.running_var',
    "layer2.0.conv1.weight",
    # 'layer2.0.bn1.weight',
    # 'layer2.0.bn1.bias',
    # 'layer2.0.bn1.running_mean',
    # 'layer2.0.bn1.running_var',
    "layer2.0.conv2.weight",
    # 'layer2.0.bn2.weight',
    # 'layer2.0.bn2.bias',
    # 'layer2.0.bn2.running_mean',
    # 'layer2.0.bn2.running_var',
    # 'layer2.0.downsample.0.weight',
    # 'layer2.0.downsample.1.weight',
    # 'layer2.0.downsample.1.bias',
    # 'layer2.0.downsample.1.running_mean',
    # 'layer2.0.downsample.1.running_var',
    "layer2.1.conv1.weight",
    # 'layer2.1.bn1.weight',
    # 'layer2.1.bn1.bias',
    # 'layer2.1.bn1.running_mean',
    # 'layer2.1.bn1.running_var',
    "layer2.1.conv2.weight",
    # 'layer2.1.bn2.weight',
    # 'layer2.1.bn2.bias',
    # 'layer2.1.bn2.running_mean',
    # 'layer2.1.bn2.running_var',
    "layer3.0.conv1.weight",
    # 'layer3.0.bn1.weight',
    # 'layer3.0.bn1.bias',
    # 'layer3.0.bn1.running_mean',
    # 'layer3.0.bn1.running_var',
    "layer3.0.conv2.weight",
    # 'layer3.0.bn2.weight',
    # 'layer3.0.bn2.bias',
    # 'layer3.0.bn2.running_mean',
    # 'layer3.0.bn2.running_var',
    # 'layer3.0.downsample.0.weight',
    # 'layer3.0.downsample.1.weight',
    # 'layer3.0.downsample.1.bias',
    # 'layer3.0.downsample.1.running_mean',
    # 'layer3.0.downsample.1.running_var',
    "layer3.1.conv1.weight",
    # 'layer3.1.bn1.weight',
    # 'layer3.1.bn1.bias',
    # 'layer3.1.bn1.running_mean',
    # 'layer3.1.bn1.running_var',
    "layer3.1.conv2.weight",
    # 'layer3.1.bn2.weight',
    # 'layer3.1.bn2.bias',
    # 'layer3.1.bn2.running_mean',
    # 'layer3.1.bn2.running_var',
    "layer4.0.conv1.weight",
    # 'layer4.0.bn1.weight',
    # 'layer4.0.bn1.bias',
    # 'layer4.0.bn1.running_mean',
    # 'layer4.0.bn1.running_var',
    "layer4.0.conv2.weight",
    # 'layer4.0.bn2.weight',
    # 'layer4.0.bn2.bias',
    # 'layer4.0.bn2.running_mean',
    # 'layer4.0.bn2.running_var',
    # 'layer4.0.downsample.0.weight',
    # 'layer4.0.downsample.1.weight',
    # 'layer4.0.downsample.1.bias',
    # 'layer4.0.downsample.1.running_mean',
    # 'layer4.0.downsample.1.running_var',
    "layer4.1.conv1.weight",
    # 'layer4.1.bn1.weight',
    # 'layer4.1.bn1.bias',
    # 'layer4.1.bn1.running_mean',
    # 'layer4.1.bn1.running_var',
    "layer4.1.conv2.weight",
    # 'layer4.1.bn2.weight',
    # 'layer4.1.bn2.bias',
    # 'layer4.1.bn2.running_mean',
    # 'layer4.1.bn2.running_var',
    "fc.weight",
    "fc.bias",
]

VGG11_CUT_LAYER_NAMES = [
    # 'features.0.weight',
    # 'features.0.bias',
    #  'features.3.weight',
    # 'features.3.bias',
    #  'features.6.weight',
    # 'features.6.bias',
    #  'features.8.weight',
    # 'features.8.bias',
    #  'features.11.weight',
    # 'features.11.bias',
    #  'features.13.weight',
    # 'features.13.bias',
    #      'features.16.weight',
    # 'features.16.bias',
    #      'features.18.weight',
    # 'features.18.bias',
    #  'classifier.0.weight',
    # 'classifier.0.bias',
    #  'classifier.3.weight',
    # 'classifier.3.bias',
    #  'classifier.6.weight',
    # 'classifier.6.bias'
]

MAT_NAME = {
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
        "cifar100": [
            "layer3.0.conv1.weight",
            "layer3.0.gn1.weight",
            "layer3.0.gn1.bias",
            "layer3.0.conv2.weight",
            "layer3.0.gn2.weight",
            "layer3.0.gn2.bias",
            "layer3.1.conv1.weight",
            "layer3.1.gn1.weight",
            "layer3.1.gn1.bias",
            "layer3.1.conv2.weight",
            "layer3.1.gn2.weight",
            "layer3.1.gn2.bias",
            "layer4.0.conv1.weight",
            "layer4.0.gn1.weight",
            "layer4.0.gn1.bias",
            "layer4.0.conv2.weight",
            "layer4.0.gn2.weight",
            "layer4.0.gn2.bias",
            "layer4.1.conv1.weight",
            "layer4.1.gn1.weight",
            "layer4.1.gn1.bias",
            "layer4.1.conv2.weight",
            "layer4.1.gn2.weight",
            "layer4.1.gn2.bias",
        ],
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


def generate_model_mask(net: nn.Module, mat_name, part_array):
    submodel_masks = {}
    for name, _ in net.named_parameters():
        if name not in mat_name:
            continue
        submodel_masks[name] = []
        if sum(part_array) != 100:
            raise Exception("range_list总和不为100")
        percent_range = [0]
        for i in range(len(part_array)):
            percent_range.append(part_array[i] + percent_range[-1])
        # K_i: 该层的总节点数（这里是输出通道数）
        shape = net.state_dict()[name].shape
        K_i = shape[0]
        for idx in range(1, len(percent_range)):
            left = percent_range[idx - 1] / 100
            right = percent_range[idx] / 100
            # 计算该子模型的大小
            indices = list(range(int(K_i * left), int(K_i * right)))
            # 创建mask
            mask = torch.zeros(shape, dtype=torch.float32)
            mask[indices] = 1
            mask = mask
            submodel_masks[name].append(mask)
    return submodel_masks


def apply_mask(net: nn.Module, masks: dict, idx):
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name in masks:
                param.data.mul_(masks[name][idx].to(param.device))


def aggregate_updates_simplified(
    global_model, client_updates, masks, all_client_indices: list[dict]
):
    if not client_updates:
        return

    device = next(global_model.parameters()).device
    global_state_dict = global_model.state_dict()

    # 初始化累加器和计数器
    param_accumulator = {}
    param_counter = {}
    for name, param in global_state_dict.items():
        param_accumulator[name] = torch.zeros_like(param).to(device)
        param_counter[name] = torch.zeros_like(param, dtype=torch.float32).to(
            device
        )  # 强制使用float32

    with torch.no_grad():
        for client_state, indices in zip(client_updates, all_client_indices):
            for name, param in client_state.items():
                if name not in global_state_dict:
                    continue

                if name in masks.keys():
                    mask = masks[name][indices].to(device)
                    param_accumulator[name] += param * mask
                    param_counter[name] += mask.float()  # 确保mask也是float类型
                else:
                    param_accumulator[name] += param
                    param_counter[name] += 1.0

        # 计算平均值并更新全局模型
        for name, param in global_state_dict.items():
            counter = param_counter[name]
            update_mask = (counter > 0).float()
            counter[counter == 0] = 1.0

            averaged_param = param_accumulator[name] / counter
            new_param = param * (1 - update_mask) + averaged_param * update_mask
            param.copy_(new_param)


class ResNetClientSide_GN(nn.Module):
    def __init__(self, block, num_blocks, num_groups=32):
        super(ResNetClientSide_GN, self).__init__()
        self.in_channels = 64
        self.num_groups = num_groups

        # 客户端包含前面的特征提取层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(self.num_groups if 64 % self.num_groups == 0 else 1, 64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        
        # 可以选择在这里切分，或者包含layer4
        # 这里选择在layer3之后切分
        
    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride_val in strides:
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    stride_val,
                    num_groups=self.num_groups,
                )
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        return out


class ResNetServerSide_GN(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100, num_groups=32):
        super(ResNetServerSide_GN, self).__init__()
        self.num_groups = num_groups
        
        # 服务端从layer4开始，输入通道数为256（layer3的输出）
        self.in_channels = 256 * block.expansion
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride_val in strides:
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    stride_val,
                    num_groups=self.num_groups,
                )
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.layer4(x)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


class ClientSide(nn.Module):
    def __init__(self, use_data, use_model):
        super(ClientSide, self).__init__()
        self.use_data = use_data
        self.use_model = use_model
        if use_model == "mlp":
            self.layer_input = nn.Linear(mat_size[use_data][0], mat_size[use_data][1])
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout()
        elif use_model == "cnn" and use_data in ("mnist", "cifar10"):
            self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
            self.dropout1 = nn.Dropout(0.25)
        elif use_model == "cnn" and use_data == "cifar100":
            return None
        elif use_model == "cnn" and use_data == "tiny-imagenet":
            pass
        else:
            raise Exception(
                f"无法创建ClientSide，未识别use_model：{use_model}和use_data：{use_data}"
            )

    def forward(self, x):
        if self.use_model == "mlp":
            x = x.view(-1, x.shape[1] * x.shape[-2] * x.shape[-1])
            x = self.layer_input(x)
            x = self.dropout(x)
            x = self.relu(x)
        elif self.use_model == "cnn" and self.use_data in ("mnist", "cifar10"):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.dropout1(x)
            x = self.pool(F.relu(self.conv2(x)))
            x = self.dropout1(x)
            x = self.pool(F.relu(self.conv3(x)))
            x = self.dropout1(x)
        elif self.use_model == "cnn" and self.use_data == "cifar100":
            pass
        elif self.use_model == "cnn" and self.use_data == "tiny-imagenet":
            pass
        return x


# 定义服务端的神经网络模型
class ServerSide(nn.Module):
    def __init__(self, use_data, use_model):
        super(ServerSide, self).__init__()
        self.use_data = use_data
        self.use_model = use_model
        if use_model == "mlp":
            self.layer_hidden = nn.Linear(mat_size[use_data][1], mat_size[use_data][2])
        elif use_model == "cnn" and use_data in ("mnist", "cifar10"):
            self.dropout2 = nn.Dropout(0.5)
            self.fc1 = nn.Linear(128 * 4 * 4, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, 10)
        elif use_model == "cnn" and use_data == "cifar100":
            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 100)
        elif use_model == "cnn" and use_data == "tiny-imagenet":
            pass
        else:
            raise Exception(
                f"无法创建ClientSide，未识别use_model：{use_model}和use_data：{use_data}"
            )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        if self.use_model == "mlp":
            x = self.layer_hidden(x)
        elif self.use_model == "cnn" and self.use_data in ("mnist", "cifar100"):
            x = F.relu(self.fc1(x))
            x = self.dropout2(x)
            x = F.relu(self.fc2(x))
            x = self.dropout2(x)
            x = self.fc3(x)
        elif self.use_model == "cnn" and self.use_data == "cifar100":
            pass
        elif self.use_model == "cnn" and self.use_data == "tiny-imagenet":
            pass
        return x


class CNNMnist(nn.Module):
    def __init__(self):
        super(CNNMnist, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, x.shape[1] * x.shape[2] * x.shape[3])
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x


class CNNCifar(nn.Module):
    def __init__(self, num_classes):
        super(CNNCifar, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class BetterCifarCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(BetterCifarCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class BetterCifarCNNWithoutBN(nn.Module):
    def __init__(self, num_classes=10):
        super(BetterCifarCNNWithoutBN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)  # 卷积层后的dropout
        self.dropout2 = nn.Dropout(0.5)  # 全连接层的dropout
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # 增加隐藏层大小
        self.fc2 = nn.Linear(512, 256)  # 增加一个全连接层
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout1(x)  # 在卷积层后加dropout

        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)

        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout1(x)

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


class CustomLeNet(nn.Module):
    def __init__(self):
        super(CustomLeNet, self).__init__()
        # 定义卷积层
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=32, kernel_size=3, padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=1
        )
        self.conv4 = nn.Conv2d(
            in_channels=64, out_channels=64, kernel_size=3, padding=1
        )
        self.conv5 = nn.Conv2d(
            in_channels=64, out_channels=128, kernel_size=3, padding=1
        )
        self.conv6 = nn.Conv2d(
            in_channels=128, out_channels=128, kernel_size=3, padding=1
        )

        # 定义批量归一化层
        self.bn32 = nn.BatchNorm2d(32)
        self.bn64 = nn.BatchNorm2d(64)
        self.bn128 = nn.BatchNorm2d(128)

        # 定义全连接层
        # self.fc1 = nn.Linear(in_features=128 * 8 * 8, out_features=382)  # 假设输入图像大小为32x32
        self.fc1 = nn.Linear(
            in_features=1152, out_features=382
        )  # 假设输入图像大小为32x32
        self.fc2 = nn.Linear(in_features=382, out_features=192)
        self.fc3 = nn.Linear(in_features=192, out_features=10)

    def forward(self, x):
        # 第一组卷积层 -> ReLU -> 批量归一化
        x = F.relu(self.bn32(self.conv1(x)))
        # 第二组卷积层 -> ReLU -> 批量归一化 -> 池化层
        x = F.relu(self.bn32(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)

        # 第三组卷积层 -> ReLU -> 批量归一化
        x = F.relu(self.bn64(self.conv3(x)))
        # 第四组卷积层 -> ReLU -> 批量归一化 -> 池化层
        x = F.relu(self.bn64(self.conv4(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)

        # 第五组卷积层 -> ReLU -> 批量归一化
        x = F.relu(self.bn128(self.conv5(x)))
        # 第六组卷积层 -> ReLU -> 批量归一化 -> 池化层
        x = F.relu(self.bn128(self.conv6(x)))
        x = F.max_pool2d(x, kernel_size=2, stride=2)

        # 展平特征图
        x = x.view(x.size(0), -1)
        # print(x.shape)
        # 全连接层1 -> ReLU
        x = F.relu(self.fc1(x))
        # 全连接层2 -> ReLU
        x = F.relu(self.fc2(x))
        # 输出层 -> Softmax
        x = self.fc3(x)
        return x


class ResNet_GN(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100, num_groups=32):
        super(ResNet_GN, self).__init__()
        self.in_channels = 64
        self.num_groups = num_groups

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # 初始层的GN
        self.gn1 = nn.GroupNorm(self.num_groups if 64 % self.num_groups == 0 else 1, 64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride_val in strides:
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    stride_val,
                    num_groups=self.num_groups,
                )
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


class Bottleneck_GN(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, num_groups=32):
        super().__init__()
        mid = out_channels

        def gn(c):  # 若分组不整除则退化为 LayerNorm风格的 GN(1组)
            g = num_groups if c % num_groups == 0 else 1
            return nn.GroupNorm(g, c)

        self.conv1 = nn.Conv2d(in_channels, mid, kernel_size=1, bias=False)
        self.gn1 = gn(mid)
        self.conv2 = nn.Conv2d(
            mid, mid, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.gn2 = gn(mid)
        self.conv3 = nn.Conv2d(
            mid, out_channels * self.expansion, kernel_size=1, bias=False
        )
        self.gn3 = gn(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                gn(out_channels * self.expansion),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.gn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.gn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNetGN_ImageNet(nn.Module):
    """标准 ResNet-GN（无BN）用于 ImageNet，默认 ResNet-50 配置 [3,4,6,3]"""

    def __init__(
        self, block=Bottleneck_GN, layers=(3, 4, 6, 3), num_classes=1000, num_groups=32
    ):
        super().__init__()
        self.in_channels = 64
        self.num_groups = num_groups

        # stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.gn1 = nn.GroupNorm(num_groups if 64 % num_groups == 0 else 1, 64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # stages
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                block(self.in_channels, out_channels, s, num_groups=self.num_groups)
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.gn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class ResNetClientSide_GN_IM(nn.Module):
    def __init__(self, layers=(3, 4, 6, 3), num_groups=32):
        super().__init__()
        self.num_groups = num_groups
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.gn1 = nn.GroupNorm(num_groups if 64 % num_groups == 0 else 1, 64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        self.layer1 = self._make_layer(Bottleneck_GN, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(Bottleneck_GN, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(Bottleneck_GN, 256, layers[2], stride=2)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                block(self.in_channels, out_channels, s, num_groups=self.num_groups)
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.gn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


class ResNetServerSide_GN_IM(nn.Module):
    def __init__(self, layers=(3, 4, 6, 3), num_classes=1000, num_groups=32):
        super().__init__()
        self.num_groups = num_groups
        self.in_channels = 256 * Bottleneck_GN.expansion  # 接 layer3 输出通道

        self.layer4 = self._make_layer(Bottleneck_GN, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Bottleneck_GN.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(
                block(self.in_channels, out_channels, s, num_groups=self.num_groups)
            )
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def get_imagenet_resnet50_gn(num_classes=1000, num_groups=32):
    return ResNetGN_ImageNet(
        Bottleneck_GN, (3, 4, 6, 3), num_classes=num_classes, num_groups=num_groups
    )


def get_imagenet_resnet50_gn_split(num_classes=1000, num_groups=32):
    client = ResNetClientSide_GN_IM(layers=(3, 4, 6, 3), num_groups=num_groups)
    server = ResNetServerSide_GN_IM(
        layers=(3, 4, 6, 3), num_classes=num_classes, num_groups=num_groups
    )
    return client, server


class CustomVGG11(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(CustomVGG11, self).__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.conv_layers = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.linear_layers = nn.Sequential(
            nn.Linear(in_features=512 * 7 * 7, out_features=4096),
            nn.ReLU(),
            nn.Dropout2d(0.5),
            nn.Linear(in_features=4096, out_features=4096),
            nn.ReLU(),
            nn.Dropout2d(0.5),
            nn.Linear(in_features=4096, out_features=num_classes),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.linear_layers(x)
        return x


class BasicBlock_GN(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, num_groups=32):
        super(BasicBlock_GN, self).__init__()
        gn_groups1 = num_groups if out_channels % num_groups == 0 else 1
        gn_groups2 = num_groups if out_channels % num_groups == 0 else 1

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        
        self.gn1 = nn.GroupNorm(gn_groups1, out_channels)  # 替换 BN
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.gn2 = nn.GroupNorm(gn_groups2, out_channels)  # 替换 BN

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != self.expansion * out_channels:
            shortcut_gn_groups = (
                num_groups if (self.expansion * out_channels) % num_groups == 0 else 1
            )
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    self.expansion * out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.GroupNorm(
                    shortcut_gn_groups, self.expansion * out_channels
                ),  # 替换 BN
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.gn2(out)
        out += self.shortcut(identity)
        out = self.relu(out)
        return out


def get_model(data_name: str, model_name: str, is_splitfl: bool = False):
    if not is_splitfl:
        if data_name == "mnist" and model_name == "mlp":
            return MLP(28 * 28, 200, 10)
        elif data_name == "cifar10" and model_name == "mlp":
            return MLP(32 * 32 * 3, 2048, 10)
        elif data_name == "cifar100" and model_name == "mlp":
            return MLP(32 * 32 * 3, 4096, 100)
        elif data_name == "tinyimagenet" and model_name == "mlp":
            return MLP(3 * 64 * 64, 4096, 200)
        elif data_name == "mnist" and model_name == "cnn":
            return BetterCifarCNNWithoutBN(10)
        elif data_name == "cifar10" and model_name == "cnn":
            return BetterCifarCNNWithoutBN(10)
        elif data_name == "cifar100" and model_name == "resnet":
            return ResNet_GN(
                BasicBlock_GN,
                [2, 2, 2, 2],
                num_classes=100,
                num_groups=32,
            )
        elif data_name == "tinyimagenet" and model_name == "lenet":
            return CustomLeNet()
        elif data_name == "tinyimagenet" and model_name in ("resnet", ):
            return get_imagenet_resnet50_gn(num_classes=200, num_groups=32)
        elif model_name == "vgg11":
            net = torchvision.models.vgg11(weights=False)
            return net
        else:
            raise Exception("无法识别data_name或者model_name")
    else:
        if data_name == "cifar100" and model_name == "resnet":
            return ResNetClientSide_GN(
                BasicBlock_GN,
                [2, 2, 2, 2],
                num_groups=32,
            ), ResNetServerSide_GN(
                BasicBlock_GN,
                [2, 2, 2, 2],
                num_classes=100,
                num_groups=32,
            )
        elif model_name in ["mlp", "cnn"]:
            return ClientSide(data_name, model_name), ServerSide(data_name, model_name)
        elif data_name == "tinyimagenet" and model_name in ("resnet", ):
            return get_imagenet_resnet50_gn_split(num_classes=200, num_groups=32)
        else:
            raise Exception("无法识别data_name或者model_name")


if __name__ == "__main__":
    net = get_model("mnist", "mlp")
    for name, param in net.named_parameters():
        print(f"name: {name}, shape: {param.shape}")
