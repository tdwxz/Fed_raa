#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # federated arguments
    # parser.add_argument('--epochs', type=int, default=10, help="rounds of training")
    parser.add_argument('--epochs', type=int, default=100, help="rounds of training")
    parser.add_argument('--num_users', type=int, default=10, help="number of users: K")
    parser.add_argument('--frac', type=float, default=1, help="the fraction of clients: C")
    parser.add_argument('--local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=64, help="local batch size: B")
    parser.add_argument('--bs', type=int, default=128, help="test batch size")
    parser.add_argument('--lr', type=float, default=0.005, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD momentum (default: 0.5)")
    parser.add_argument('--split', type=str, default='user', help="train-test split type, user or sample")

    """
    ========================== mya add content ===========================
    """
    # 让train_ram_fed更方便
    parser.add_argument('--client_cmp', type=int, default=1, help="clientHeterogeneityLvl")
    parser.add_argument('--part_array', type=int, default=4, help="Divide the neural network into parts")
    parser.add_argument('--my_iid', type=int, default=1, help="客户端的数据是否是iid的")
    parser.add_argument('--my_alpha', type=float, default=0.5, help="数据的异构程度")
    parser.add_argument('--K', type=float, default=-1, help='K值，如果为-1，那么表示错误')
    parser.add_argument('--getK', type=int, default=1, help="默认为获得客户端的算力矩阵")
    parser.add_argument('--select_submodel_type', type=int, default=0, help="选择子模型的类型，用于做消融实验")
    parser.add_argument('--stop_time', type=float, default=1000)
    
    # parser.add_argument('--save_dir')
    """
    *************************************************************
    """


    # model arguments
    parser.add_argument('--model', type=str, default='mlp', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9, help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to use for convolution')
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than strided convolutions")
    parser.add_argument('--local_rank', type=int, help='Required argument for torch.distributed.launch, similar as rank')

    # other arguments
    parser.add_argument('--dataset', type=str, default='agnews', help="name of dataset")
    parser.add_argument('--iid', action='store_true', help='whether i.i.d or not')
    parser.add_argument('--num_classes', type=int, default=4, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=3, help="number of channels of imges")
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID, -1 for CPU")
    parser.add_argument('--stopping_rounds', type=int, default=10, help='rounds of early stopping')
    parser.add_argument('--verbose', action='store_true', help='verbose print')
    parser.add_argument('--seed', type=int, default=3, help='random seed (default: 1)')
    parser.add_argument('--all_clients', action='store_true', help='aggregation over all clients')
    parser.add_argument('--alpha', type=float, default=0.01, help="alpha")
    parser.add_argument('--model_training_typep', type=str, default='S', help='model_training_typep')
    parser.add_argument('--method', type=str, default='our1', help='method')
    parser.add_argument('--debug', type=bool, default=False)

    args = parser.parse_args()
    return args
