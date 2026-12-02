import torch
from pytorch_lightning import Trainer
import os
import time
import json
import random
import argparse
import datetime
import numpy as np
import sys
import pytorch_lightning as pl
from set_args import get_args
# sys.path.append('/data/zhangyiding/text-molecule/text_molecule_model')
# from dataset.text_smiles import TextSmilesDataset

from core.pipeline import TrainValPipeline

if __name__ == "__main__":
    cfg = get_args()


    Pipeline = TrainValPipeline(config=cfg)
    Pipeline.run()

    # data_module = TextSmilesDataset(train_data_path=args.train_data_path, val_data_path=args.val_data_path,
    #                 total_seq_len=args.max_smiles_len, batch_size=64)
    #
    # data_module.setup(stage='fit')

