from torch.utils.data import Dataset
import sys
import os
from PIL import Image
import io
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import torch
import random
import torchvision.transforms as transforms

CIFAR100_TRAIN_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_TRAIN_STD = (0.2675, 0.2565, 0.2761)

def get_optimal_cifar100_transforms():
    # 训练集的数据增强
    transform_train = transforms.Compose(
        [
            # 1. 随机裁剪：从图像中随机裁剪一个 32x32 的区域，并用 4 像素填充，
            # 增加位置上的不变性。
            transforms.RandomCrop(32, padding=4),
            # 2. 随机水平翻转：以 50% 的概率水平翻转图像，增加对左右对称变化的鲁棒性。
            transforms.RandomHorizontalFlip(),
            # 3. ToTensor：将 PIL Image 或 NumPy ndarray 转换为 PyTorch Tensor。
            # 同时将像素值从 [0, 255] 缩放到 [0.0, 1.0]。
            transforms.ToTensor(),
            # 4. Normalize：使用 CIFAR-100 的标准均值和标准差对每个通道进行归一化。
            # 这一步将像素值转换到以 0 为中心，标准差为 1 的分布，对模型训练至关重要。
            transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD),
            # 5. RandomErasing (Cutout 的一种变体)：随机遮挡图像的矩形区域，
            # 强制模型关注图像中未被遮挡的其他部分，提高模型的鲁棒性和泛化能力。
            transforms.RandomErasing(
                p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False
            ),
            # 6. AutoAugment (可选，但非常强大)：
            # PyTorch 提供的自动数据增强策略，通过搜索最佳增强组合来提高性能。
            # 对于 CIFAR-100，通常会使用 CIFAR100Policy。
            # 注意：AutoAugment 应该放在 ToTensor() 之前，因为它操作的是 PIL Image。
            # 如果要使用它，需要将它放在 ToTensor() 之前，然后重新调整 Normalize 的位置。
            # 这里给出的组合是标准的顺序，如果添加 AutoAugment，需要调整顺序：
            # transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR100),
            # transforms.ToTensor(),
            # transforms.Normalize(...),
            # transforms.RandomErasing(...)
        ]
    )

    # 测试集的预处理（通常只进行 ToTensor 和 Normalize）
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD),
        ]
    )

    return transform_train, transform_test



class TinyImageNet(Dataset):
    images_mem_cache = None  # 类变量，用于缓存图片数据
    def __init__(self, root, data_idx=None, train=True, transform=None):
        self.Train = train
        self.root_dir = root
        self.transform = transform
        self.train_dir = os.path.join(self.root_dir, "train")
        self.val_dir = os.path.join(self.root_dir, "val")
        self.data_idx = data_idx

        if (self.Train):
            self._create_class_idx_dict_train()
        else:
            self._create_class_idx_dict_val()

        self._make_dataset(self.Train)

        words_file = os.path.join(self.root_dir, "words.txt")
        wnids_file = os.path.join(self.root_dir, "wnids.txt")

        self.set_nids = set()
        with open(wnids_file, 'r') as fo:
            data = fo.readlines()
            for entry in data:
                self.set_nids.add(entry.strip("\n"))

        self.class_to_label = {}
        with open(words_file, 'r') as fo:
            data = fo.readlines()
            for entry in data:
                words = entry.split("\t")
                if words[0] in self.set_nids:
                    self.class_to_label[words[0]] = (words[1].strip("\n").split(","))[0]
        
        
        # 只在第一次实例化时加载图片到内存
        if TinyImageNet.images_mem_cache is None:
            TinyImageNet.images_mem_cache = []
            for img_path, tgt in self.images:
                with open(img_path, 'rb') as f:
                    img_bytes = f.read()
                TinyImageNet.images_mem_cache.append((img_bytes, tgt))
        self.images_mem = TinyImageNet.images_mem_cache
                
    def _create_class_idx_dict_train(self):
        if sys.version_info >= (3, 5):
            classes = [d.name for d in os.scandir(self.train_dir) if d.is_dir()]
        else:
            classes = [d for d in os.listdir(self.train_dir) if os.path.isdir(os.path.join(self.train_dir, d))]
        classes = sorted(classes)
        num_images = 0
        for root, dirs, files in os.walk(self.train_dir):
            for f in files:
                if f.endswith(".JPEG"):
                    num_images = num_images + 1

        self.len_dataset = num_images

        self.tgt_idx_to_class = {i: classes[i] for i in range(len(classes))}
        self.class_to_tgt_idx = {classes[i]: i for i in range(len(classes))}

    def _create_class_idx_dict_val(self):
        val_annotations_file = os.path.join(self.val_dir, "val_annotations.txt")
        self.val_img_to_class = {}
        set_of_classes = set()
        with open(val_annotations_file, 'r') as fo:
            entry = fo.readlines()
            for data in entry:
                words = data.split("\t")
                self.val_img_to_class[words[0]] = words[1]
                set_of_classes.add(words[1])

        self.len_dataset = len(list(self.val_img_to_class.keys()))
        classes = sorted(list(set_of_classes))
        # self.idx_to_class = {i:self.val_img_to_class[images[i]] for i in range(len(images))}
        self.class_to_tgt_idx = {classes[i]: i for i in range(len(classes))}
        self.tgt_idx_to_class = {i: classes[i] for i in range(len(classes))}

    def _make_dataset(self, Train=True):
        self.images = []
        if Train:
            img_root_dir = self.train_dir
            list_of_dirs = [target for target in self.class_to_tgt_idx.keys()]
        else:
            img_root_dir = self.val_dir
            list_of_dirs = ["images"]

        for tgt in list_of_dirs:
            dirs = os.path.join(img_root_dir, tgt)
            if not os.path.isdir(dirs):
                continue

            for root, _, files in sorted(os.walk(dirs)):
                for fname in sorted(files):
                    if (fname.endswith(".JPEG")):
                        path = os.path.join(root, fname)
                        if Train:
                            item = (path, self.class_to_tgt_idx[tgt])
                        else:
                            item = (path, self.class_to_tgt_idx[self.val_img_to_class[fname]])
                        self.images.append(item)

    def return_label(self, idx):
        return [self.class_to_label[self.tgt_idx_to_class[i.item()]] for i in idx]

    def __len__(self):
        if self.data_idx is not None:
            return len(self.data_idx)
        else:
            return self.len_dataset

    def __getitem__(self, idx):
        if self.data_idx is not None:
            img_bytes, tgt = self.images_mem[self.data_idx[idx]]
        else:
            img_bytes, tgt = self.images_mem[idx]
        sample = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, tgt

from models.FederatedData import TinyImageNet

class FederatedDataset:
    _global_train_dataset = None
    _global_test_dataset = None

    def __init__(self, dataset_name, client_num, is_iid=True, alpha=0.5, ratios=None, transform=None, root='../data'):
        self.dataset_name = dataset_name.lower()
        self.client_num = client_num
        self.is_iid = is_iid
        self.alpha = alpha
        self.ratios = ratios
        self.transform = transform
        self.root = root

        # 只加载一次全局数据集
        if FederatedDataset._global_train_dataset is None or FederatedDataset._global_test_dataset is None:
            FederatedDataset._global_train_dataset, FederatedDataset._global_test_dataset = self._get_base_dataset()
        self.train_dataset = FederatedDataset._global_train_dataset
        self.test_dataset = FederatedDataset._global_test_dataset

        self.dict_users = self._split_users()
        self.train_datas = [Subset(self.train_dataset, self.dict_users[i]) for i in range(client_num)]

    def _get_base_dataset(self):
        if self.dataset_name == 'mnist':
            trans = self.transform or transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
            train_dataset = datasets.MNIST(self.root, train=True, download=True, transform=trans)
            test_dataset = datasets.MNIST(self.root, train=False, download=True, transform=trans)
        elif self.dataset_name == 'cifar10':
            trans = self.transform or transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
            train_dataset = datasets.CIFAR10(self.root, train=True, download=True, transform=trans)
            test_dataset = datasets.CIFAR10(self.root, train=False, download=True, transform=trans)
        elif self.dataset_name == 'cifar100':
            train_transfrom, test_transform = get_optimal_cifar100_transforms()
            train_dataset = datasets.CIFAR100(self.root, train=True, download=True, transform=train_transfrom)
            test_dataset = datasets.CIFAR100(self.root, train=False, download=True, transform=test_transform)
        elif self.dataset_name == 'tinyimagenet':
            trans = self.transform or transforms.Compose([transforms.ToTensor()])
            train_dataset = TinyImageNet(self.root + '/tiny-imagenet-200', train=True, transform=trans)
            test_dataset = TinyImageNet(self.root + '/tiny-imagenet-200', train=False, transform=trans)
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")
        return train_dataset, test_dataset

    def _split_users(self):
        if self.is_iid:
            return self._iid_split()
        else:
            return self._noniid_split()

    def _iid_split(self):
        total_num = len(self.train_dataset)
        all_indices = list(range(total_num))
        if self.ratios is None:
            ratios = [1.0 / self.client_num] * self.client_num
        else:
            ratios = self.ratios
        dict_users = {}
        for i in range(self.client_num):
            sample_num = int(total_num * ratios[i])
            dict_users[i] = random.sample(all_indices, sample_num)
        return dict_users

    def _noniid_split(self):
        # TinyImageNet 需支持 targets 属性或 labels
        labels = getattr(self.train_dataset, 'targets', None)
        if labels is None:
            labels = getattr(self.train_dataset, 'labels', None)
        if labels is None:
            # TinyImageNet 没有 targets/labels属性时，需自己实现
            labels = [tgt for _, tgt in self.train_dataset.images]
        type_num = 10 if self.dataset_name in ['mnist', 'cifar10'] else (100 if self.dataset_name == 'cifar100' else 200)
        indices_per_class = []
        for i in range(type_num):
            idx = [j for j, label in enumerate(labels) if label == i]
            indices_per_class.append(idx)
        if self.ratios is None:
            ratios = [1.0 / self.client_num] * self.client_num
        else:
            ratios = self.ratios
        dict_users = {}
        for i in range(self.client_num):
            choice_type_num = max(1, int(type_num * self.alpha))
            choice_type = random.sample(range(0, type_num), choice_type_num)
            sample_num = int(len(self.train_dataset) * ratios[i])
            each_type_num = sample_num // choice_type_num
            dict_user = []
            for t in choice_type:
                select_idx = random.sample(indices_per_class[t], min(each_type_num, len(indices_per_class[t])))
                dict_user += select_idx
            # 若分配不够，随机补齐
            while len(dict_user) < sample_num:
                t = random.choice(choice_type)
                idx_pool = list(set(indices_per_class[t]) - set(dict_user))
                if idx_pool:
                    dict_user.append(random.choice(idx_pool))
                else:
                    break
            dict_users[i] = dict_user
        return dict_users

# 用法示例
if __name__ == '__main__':
    # 10个客户端，MNIST，non-iid，alpha=0.3，每个客户端50%数据
    fed_data = FederatedDataset('mnist', client_num=10, is_iid=False, alpha=0.3, ratios=[0.5]*10)
    print(len(fed_data.train_datas[0]))  # 第一个客户端的数据量
    print(len(fed_data.train_dataset), len(fed_data.test_dataset))

def test_tinyimagenet():
    # 假设数据集路径如下，请根据实际情况修改
    root = '/home/ubuntu/ram-fed/RA_Fed_experiment/data/tiny-imagenet-200'
    import time
    start = time.time()
    dataset1 = TinyImageNet(root, train=True)
    print("Loading time for dataset1:", time.time() - start)
    start = time.time()
    dataset2 = TinyImageNet(root, train=True)
    print("Loading time for dataset2:", time.time() - start)

    # 检查图片缓存是否只加载了一次（对象 id 应该相同）
    print("images_mem_cache id:", id(TinyImageNet.images_mem_cache))
    print("dataset1.images_mem id:", id(dataset1.images_mem))
    print("dataset2.images_mem id:", id(dataset2.images_mem))
    assert id(dataset1.images_mem) == id(dataset2.images_mem)
    assert id(dataset1.images_mem) == id(TinyImageNet.images_mem_cache)

    # 检查数据集长度
    print("dataset1 length:", len(dataset1))
    print("dataset2 length:", len(dataset2))

    # 检查取样是否一致
    img1, label1 = dataset1[0]
    img2, label2 = dataset2[0]
    print("First label:", label1, label2)
    assert label1 == label2
    assert img1.size == img2.size

    print("All checks passed.")

def test_federated_dataset():
    import collections
    datasets_to_test = [
        ('mnist', 10),
        ('cifar10', 10),
        ('cifar100', 10),
        ('tinyimagenet', 5)
    ]
    for ds_name, client_num in datasets_to_test:
        print(f"\nTesting {ds_name} ...")
        try:
            # 测试IID
            fed_data_iid = FederatedDataset(ds_name, client_num=client_num, is_iid=True, ratios=[0.2]*client_num)
            # 测试non-IID
            fed_data_noniid = FederatedDataset(ds_name, client_num=client_num, is_iid=False, ratios=[0.2]*client_num)
            
            for mode, fed_data in [('IID', fed_data_iid), ('non-IID', fed_data_noniid)]:
                print(f"  [{mode}] Train set size: {len(fed_data.train_dataset)}")
                print(f"  [{mode}] Test set size: {len(fed_data.test_dataset)}")
                print(f"  [{mode}] Client 0 subset size: {len(fed_data.train_datas[0])}")

                # 统计全局类别分布
                global_labels = []
                for i in range(len(fed_data.train_dataset)):
                    _, label = fed_data.train_dataset[i]
                    global_labels.append(label)
                global_counter = collections.Counter(global_labels)
                print(f"  [{mode}] Global label distribution: {dict(global_counter)}")

                # 统计每个客户端的类别分布
                for cid in range(client_num):
                    client_labels = []
                    for i in range(len(fed_data.train_datas[cid])):
                        _, label = fed_data.train_datas[cid][i]
                        client_labels.append(label)
                    client_counter = collections.Counter(client_labels)
                    print(f"    [{mode}] Client {cid} label distribution: {dict(client_counter)}")
                
                # 尝试取一个样本
                sample, label = fed_data.train_datas[0][0]
                print(f"  [{mode}] First sample type: {type(sample)}, label: {label}")
        except Exception as e:
            print(f"  Error loading {ds_name}: {e}")
            

if __name__ == "__main__":
    test_federated_dataset()
