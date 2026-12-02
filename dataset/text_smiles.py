import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import json

import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from utils.featurizer.molfeaturizer import PhysChemFeaturizer, SmilesIndexFeaturizer
import sys
sys.path.append('/data/zhangyiding/text-molecule/text_molecule_model')
from dataset.smiles import BaseDataset

class TextSmilesDataset(pl.LightningDataModule):
    def __init__(self, train_data_path: str, val_data_path: str, total_seq_len:int, test_data_path:str='',batch_size:int=32, ):
        super().__init__()
        self.train_data_path, self.val_data_path, self.test_data_path = train_data_path, val_data_path, test_data_path
        self.batch_size = batch_size
        self.smiles_seq_len = total_seq_len
        self.featurizer = SmilesIndexFeaturizer.bert_smiles_index_featurizer(total_seq_len)
        # self.smiles = ''
        # self.desrciption = ''
    

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = BaseDataset(
                input_path=self.train_data_path,
                featurizer=self.featurizer,
                total_seq_len=self.smiles_seq_len,
            )
            self.val_dataset = BaseDataset(
                input_path=self.val_data_path,
                featurizer=self.featurizer,
                total_seq_len=self.smiles_seq_len,
            )
        print(self.train_dataset[0])
          
        if stage == "test" or stage is None:
           self.test_dataset = BaseDataset(
                input_path=self.test_data_path,
                featurizer=self.featurizer,
                total_seq_len=self.smiles_seq_len,
            )
           
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)