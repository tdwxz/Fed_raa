from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import torch
import random
from models.FederatedData import TinyImageNet


def mnist_iid(dataset, num_users):
    labels = dataset.targets
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    type_num = 10
    each_type_num = client_data_num // type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        choice_type = [i for i in range(0, type_num)]
        dict_user = []
        for type in choice_type:
            select_idx = random.choices(indices[type], k=each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users

def mnist_iid_new(dataset, num_users, ratios=None):
    """
    iid采样，每个用户获得指定比例的数据（允许重叠）。
    ratios: 长度为num_users的列表，表示每个用户获得的数据比例（如[0.5]*10表示每人50%）
    """
    labels = dataset.targets
    dict_users = {}
    total_num = len(dataset)
    all_indices = list(range(total_num))
    if ratios is None:
        ratios = [1.0 / num_users] * num_users
    for i in range(num_users):
        sample_num = int(total_num * ratios[i])
        dict_users[i] = random.sample(all_indices, sample_num)
    return dict_users

def my_mnist_noniid(dataset, alpha, num_users):
    labels = dataset.targets
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    choice_type_num = int(10 * alpha)
    type_num = 10
    each_type_num = client_data_num // choice_type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        # choice_type = [random.randint(0, type_num - 1) for i in range(choice_type_num)]
        choice_type = random.sample(range(0, type_num), choice_type_num)
        dict_user = []
        for type in choice_type:
            select_idx = random.sample(indices[type], each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users

def my_mnist_noniid_new(dataset, alpha, num_users, ratios=None):
    """
    non-iid采样，每个用户获得指定比例的数据，且只采样部分类别（类别数=10*alpha）。
    ratios: 长度为num_users的列表，表示每个用户获得的数据比例（如[0.5]*10表示每人50%）
    alpha: (0,1]，越小越non-iid，每个用户只采样更少的类别
    """
    labels = dataset.targets
    dict_users = {}
    type_num = 10
    if ratios is None:
        ratios = [1.0 / num_users] * num_users
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices = idx.tolist()
        if i == 0:
            all_indices = [indices]
        else:
            all_indices.append(indices)
    for i in range(num_users):
        choice_type_num = max(1, int(type_num * alpha))
        choice_type = random.sample(range(0, type_num), choice_type_num)
        # 该用户总样本数
        sample_num = int(len(dataset) * ratios[i])
        # 平均分配到每个类别
        each_type_num = sample_num // choice_type_num
        dict_user = []
        for t in choice_type:
            select_idx = random.sample(all_indices[t], min(each_type_num, len(all_indices[t])))
            dict_user += select_idx
        # 若分配不够，随机补齐
        while len(dict_user) < sample_num:
            t = random.choice(choice_type)
            idx_pool = list(set(all_indices[t]) - set(dict_user))
            if idx_pool:
                dict_user.append(random.choice(idx_pool))
            else:
                break
        dict_users[i] = dict_user
    return dict_users

def get_mnist_data(client_num: int, is_iid: bool, alpha:float=0, transform=None):
    """
    获得mnist数据
    @param client_num:
    @param is_iid:
    @param alpha:
    @return: 训练数据集, 测试数据集, 客户端数据集合, 训练数据量, 测试数据量
    """
    if transform is None:
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    else:
        trans_mnist = transform
    train_dataset = datasets.MNIST('../data', train=True, download=True, transform=trans_mnist)
    test_dataset = datasets.MNIST('../data', train=False, download=True, transform=trans_mnist)
    if is_iid:
        dict_users = mnist_iid(train_dataset, client_num)
    else:
        dict_users = my_mnist_noniid(train_dataset, client_num)
    train_datas = []
    for i in range(client_num):
        dic = dict_users[i]
        subset_dataset = Subset(train_dataset, dic)
        train_datas.append(subset_dataset)
    return train_dataset, test_dataset, train_datas, len(train_dataset), len(test_dataset)

def get_mnist_data_new(client_num: int, is_iid: bool, ratios: list[float], alpha: float = 0, transform=None):
    """
    获得mnist数据
    @param client_num:
    @param is_iid:
    @param alpha:
    @return: 训练数据集, 测试数据集, 客户端数据集合, 训练数据量, 测试数据量
    """
    if transform is None:
        trans_mnist = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
    else:
        trans_mnist = transform
    train_dataset = datasets.MNIST(
        "../data", train=True, download=True, transform=trans_mnist
    )
    test_dataset = datasets.MNIST(
        "../data", train=False, download=True, transform=trans_mnist
    )
    if is_iid:
        dict_users = mnist_iid_new(train_dataset, client_num, ratios)
    else:
        dict_users = my_mnist_noniid_new(train_dataset, client_num, ratios)
    train_datas = []
    for i in range(client_num):
        dic = dict_users[i]
        subset_dataset = Subset(train_dataset, dic)
        train_datas.append(subset_dataset)
    return (
        train_dataset,
        test_dataset,
        train_datas,
        len(train_dataset),
        len(test_dataset),
    )


def cifar10_iid(dataset, num_users):
    labels = torch.tensor(dataset.targets)
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    type_num = 10
    each_type_num = client_data_num // type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        choice_type = [i for i in range(0, type_num)]
        dict_user = []
        for type in choice_type:
            select_idx = random.sample(indices[type], each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users

def cifar10_iid_new(dataset, num_users, ratios=None):
    """
    iid采样，每个用户获得指定比例的数据（允许重叠）。
    ratios: 长度为num_users的列表，表示每个用户获得的数据比例（如[0.5]*10表示每人50%）
    """
    total_num = len(dataset)
    all_indices = list(range(total_num))
    dict_users = {}
    if ratios is None:
        ratios = [1.0 / num_users] * num_users
    for i in range(num_users):
        sample_num = int(total_num * ratios[i])
        dict_users[i] = random.sample(all_indices, sample_num)
    return dict_users


def cifar10_noniid(dataset, alpha, num_users):
    labels = torch.tensor(dataset.targets)
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    type_num = 10
    choice_type_num = int(10 * alpha)
    each_type_num = client_data_num // choice_type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        choice_type = random.sample(range(0, type_num), choice_type_num)
        dict_user = []
        for type in choice_type:
            select_idx = random.sample(indices[type], each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users

def cifar10_noniid_new(dataset, alpha, num_users, ratios=None):
    """
    non-iid采样，每个用户获得指定比例的数据，且只采样部分类别（类别数=10*alpha）。
    ratios: 长度为num_users的列表，表示每个用户获得的数据比例（如[0.5]*10表示每人50%）
    alpha: (0,1]，越小越non-iid，每个用户只采样更少的类别
    """
    labels = torch.tensor(dataset.targets)
    dict_users = {}
    type_num = 10
    indices_per_class = []
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices_per_class.append(idx.tolist())
    if ratios is None:
        ratios = [1.0 / num_users] * num_users
    for i in range(num_users):
        choice_type_num = max(1, int(type_num * alpha))
        choice_type = random.sample(range(0, type_num), choice_type_num)
        sample_num = int(len(dataset) * ratios[i])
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

def get_cifar10_data(client_num: int, is_iid: bool, alpha: float=0, transform=None):
    """
    获取cifar10的数据
    @param client_num:
    @param is_iid:
    @param alpha:
    @return:
    """
    if transform is None:
        trans_cifar10 = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    else:
        trans_cifar10 = transform
    dataset_train = datasets.CIFAR10('../data', train=True, download=True, transform=trans_cifar10)
    dataset_test = datasets.CIFAR10('../data', train=False, download=True, transform=trans_cifar10)
    if is_iid:
        dict_users = cifar10_iid(dataset_train, client_num)
    else:
        dict_users = cifar10_noniid(dataset_train, alpha, client_num)
    train_datas = []
    for i in range(client_num):
        dic = dict_users[i]
        subset_data = Subset(dataset_train, dic)
        train_datas.append(subset_data)
    return dataset_train, dataset_test, train_datas, len(dataset_train), len(dataset_test)


def get_cifar10_data_new(client_num: int, is_iid: bool, ratios: list[float], alpha: float = 0, transform=None):
    if transform is None:
        trans_cifar10 = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
    else:
        trans_cifar10 = transform
    dataset_train = datasets.CIFAR10(
        "../data", train=True, download=True, transform=trans_cifar10
    )
    dataset_test = datasets.CIFAR10(
        "../data", train=False, download=True, transform=trans_cifar10
    )
    if is_iid:
        dict_users = cifar10_iid_new(dataset_train, client_num, ratios)
    else:
        dict_users = cifar10_noniid_new(dataset_train, alpha, client_num, ratios)
    train_datas = []
    for i in range(client_num):
        dic = dict_users[i]
        subset_data = Subset(dataset_train, dic)
        train_datas.append(subset_data)
    return (
        dataset_train,
        dataset_test,
        train_datas,
        len(dataset_train),
        len(dataset_test),
    )


def cifar100_iid(dataset, num_users):
    labels = torch.tensor(dataset.targets)
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    type_num = 100
    each_type_num = client_data_num // type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        choice_type = [i for i in range(0, type_num)]
        dict_user = []
        for type in choice_type:
            select_idx = random.sample(indices[type], each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users


def cifar100_noniid(dataset, alpha, num_users):
    labels = torch.tensor(dataset.targets)
    dict_users = {}
    indices = []
    client_data_num = len(dataset) // num_users
    type_num = 100
    choice_type_num = int(100 * alpha)
    each_type_num = client_data_num // choice_type_num
    for i in range(type_num):
        idx = torch.where(labels == i)[0]
        indices.append(idx.tolist())
    for i in range(num_users):
        # choice_type = [random.randint(0, type_num - 1) for i in range(choice_type_num)]
        choice_type = random.sample(range(0, type_num), choice_type_num)
        dict_user = []
        for type in choice_type:
            select_idx = random.sample(indices[type], each_type_num)
            dict_user += select_idx
        dict_users[i] = dict_user
    return dict_users


def get_cifar100_data(client_num, is_iid, alpha: float = 0, transform=None):
    if transform is None:
        trans_cifar100 = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])  # 这里直接用了cifar10的transform
    else:
        trans_cifar100 = transform
    dataset_train = datasets.CIFAR100('../data', train=True, download=True, transform=trans_cifar100)
    dataset_test = datasets.CIFAR100('../data', train=False, download=True, transform=trans_cifar100)
    dict_users = cifar100_iid(dataset_train, client_num) if is_iid else cifar100_noniid(dataset_train, alpha, client_num)
    train_datas = []
    for i in range(client_num):
        dic = dict_users[i]
        subset_data = Subset(dataset_train, dic)
        train_datas.append(subset_data)
    return dataset_train, dataset_test, train_datas, len(dataset_train), len(dataset_test)


def get_tin_idx_iid(client_num: int):
    """
    @param client_num:
    @return: list[list[int]]
    """
    data_idxs = []
    type_num = 200
    client_data_num = (200 * 500) // client_num
    each_type_num = client_data_num // type_num
    for i in range(client_num):
        data_idx = []
        type_cnt = 0
        while type_cnt < 200:
            data_idx += random.sample(range(type_cnt * 500, (type_cnt + 1) * 500), each_type_num)
            type_cnt += 1
        data_idxs.append(data_idx)
    return data_idxs


def get_tin_idx_noniid(client_num: int, alpha: float):
    """
    @param client_num:
    @param alpha:
    @return:
    """
    data_idxs = []
    type_num = 200
    choice_type_num = int(200 * alpha)
    client_data_num = (200 * 500) // client_num
    each_type_num = client_data_num // choice_type_num
    # choice_type = [random.randint(0, 199) for _ in range(choice_type_num)]
    for i in range(client_num):
        data_idx = []
        type_cnt = 0
        choice_type = random.sample(range(0, type_num), choice_type_num)
        for type_cnt in choice_type:
            data_idx += random.sample(range(type_cnt * 500, (type_cnt + 1) * 500), each_type_num)
            type_cnt += 1
        data_idxs.append(data_idx)
    return data_idxs


def get_tiny_imagenet(client_num, is_iid, alpha: float = 0, transform=None):
    if transform is None:
        trans_tin = data_transforms = {
            'train': transforms.Compose([
                transforms.RandomResizedCrop(64),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'val': transforms.Compose([
                transforms.Resize(64),
                transforms.CenterCrop(64),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
        }
    else:
        trans_tin = data_transforms = transform

    if is_iid:
        data_idx_lst = get_tin_idx_iid(client_num)
    else:
        data_idx_lst = get_tin_idx_noniid(client_num, alpha)

    train_datasets = []

    train_dataset = TinyImageNet('./data/tiny-imagenet-200', train=True, transform=trans_tin['train'])
    test_dataset = TinyImageNet('./data/tiny-imagenet-200', train=False, transform=trans_tin['val'])

    for data_idx in data_idx_lst:
        train_datasets.append(TinyImageNet('./data/tiny-imagenet-200', data_idx=data_idx, train=True, transform=trans_tin['train']))

    return train_dataset, test_dataset, train_datasets, len(train_dataset), len(test_dataset)


class Data:
    def __init__(self, client_num, dataset_name, is_iid, alpha:float=0, transform=None):
        self.dataset_name = dataset_name
        self.client_num = client_num
        self.is_iid = is_iid
        self.alpha = alpha
        if (not is_iid) and alpha >= 1:
            raise Exception("alpha必须处于区间(0, 1)")
        self.train_data_func = {
            'mnist': get_mnist_data,
            'cifar10': get_cifar10_data,
            'cifar100': get_cifar100_data,
            'tiny-imagenet': get_tiny_imagenet
        }
        self.train_dataset, self.test_dataset, self.train_datas, self.train_data_num, self.test_data_num = (
            self.train_data_func[self.dataset_name](client_num, is_iid, alpha, transform))


if __name__ == '__main__':
    data = Data(client_num=10, dataset_name='cifar10', is_iid=True)
