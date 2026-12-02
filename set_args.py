import os
import time
import json
import random
import argparse
import datetime
import numpy as np
import yaml

from utils.config import Config, merge_config

def parse_option():
    parser = argparse.ArgumentParser('Training and evaluation script', add_help=False)
    # Add training arguments required for training
    parser.add_argument("--task", type=str, default='molecule_text')  # Task name
    parser.add_argument("--additional_config_file", type=str, nargs='+', default=["configs/models/molqwen.yaml"])  # Additional configuration files
    parser.add_argument("--exp_name", type=str, default="train")
    parser.add_argument("--debug", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action='store_true')
    parser.add_argument("--wandb_resume_id", type=str, default=None)
    parser.add_argument("--empty_folder", action='store_true')
    parser.add_argument("--test_only", action="store_true")  # Testing only
    parser.add_argument("--num_gpus", type=int, default=2)  # Number of GPUs

    # Global config
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging_level", type=str, default="info")

    # Dataset config
    parser.add_argument("--dataset_name", type=str, default='Decoder')
    parser.add_argument("--dataset_path", type=str, default='/data/zhangyiding/text-molecule/Dataset/Decoder_test') #MOD: 修改数据集路径
    parser.add_argument("--num_workers", type=int, default=4)

    # Train & Val params
    parser.add_argument('--config', type=str, help='Path to the configuration file',default='./configs/config.yaml')
    parser.add_argument("--learning_rate",type=float,help="",default=1e-5,
                        )
    parser.add_argument("--batch_size",type=int,default=20,
                        )
    parser.add_argument("--epochs",type=int,default=1,
                        )
    parser.add_argument("--train_data_path",type=str,default='',
                        )
    parser.add_argument("--val_data_path",type=str,default='',
                        )
    parser.add_argument("--test_data_path",type=str,default='',
                        )

    parser.add_argument("--batch_size_eval", type=int, default=20)
    parser.add_argument("--ckpt_freq", type=int, default=1)
    parser.add_argument("--save_top_k", type=int, default=5)
    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=['cosine', 'plateau'])
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--warmup_steps", type=float, default=2000)
    parser.add_argument("--max_grad_norm", type=str, default='Q')
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--ckpt_path", type=str, default="last")

    parser.add_argument(
        '--num_physchem_properties', type=int, default=200, help='Adds physchem property task (how many to predict)'
    )
    parser.add_argument('--is_same_smiles', type=int, default=0, help='Adds is_same_smiles task')
    parser.add_argument('--permute', type=int, default=1, help='Permute smiles')
    parser.add_argument(
        '--max_seq_length',
        default=150,
        type=int,
        help='The maximum total input sequence length after WordPiece tokenization. \n'
             'Sequences longer than this will be truncated, and sequences shorter \n'
             'than this will be padded.',
    )
    parser.add_argument("--fine_tuning", type=bool, default=False)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoint/decoder")


    args, unparsed = parser.parse_known_args()
    return args

def load_config(args):
    cfg = Config(config_file='./configs/basic_config.yaml', **args.__dict__)
    for file in args.additional_config_file:
        merge_config(
            cfg,
            Config(file, **args.__dict__)
        )
    return cfg

def get_args():
    args = parse_option()
    cfg = load_config(args)
    return cfg
