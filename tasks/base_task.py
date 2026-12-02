# Three major responsibilities of a Task module:
# Corresponding Datasets
# TaskModel Wrapper: defining training and validation step, call appropreiate Model functions
# Callbacks: sampling / validation

from abc import ABC, abstractmethod, abstractstaticmethod
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS, EVAL_DATALOADERS, STEP_OUTPUT
from typing import Dict, Tuple, Optional
from typing_extensions import Any
import torchmetrics

import os
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LinearLR
import torch
from torch.utils.data import DataLoader
import json
import re

from models import MODEL_REGISTRY
from dataset import DATASET_REGISTRY
from utils.collator import Collator
from utils.config import Config, Struct
from utils.featurizer.featurizer import Featurizer

from deepspeed.ops.adam import DeepSpeedCPUAdam  # ZeRO-Offload 专用 CPU 优化器

class ModelWrapper(pl.LightningModule, ABC):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    @abstractmethod
    def get_featurizer(self) -> Tuple[Featurizer, Collator]:
        raise NotImplementedError

class BaseTask(ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractstaticmethod
    def print_usage():
        raise NotImplementedError

    @abstractstaticmethod
    def get_datamodule(dataset_cfg: Config, featurizer: Featurizer, collator: Collator) -> pl.LightningDataModule:
        raise NotImplementedError

    @abstractstaticmethod
    def get_model_wrapper(model_cfg: Config, train_cfg: Config) -> ModelWrapper:
        raise NotImplementedError

    @abstractstaticmethod
    def get_callbacks(callback_cfg: Optional[Config]=None) -> pl.Callback:
        raise NotImplementedError

    @abstractstaticmethod
    def get_monitor_cfg() -> Struct:
        raise NotImplementedError

class DefaultDataModule(pl.LightningDataModule):
    def __init__(self, task: str,dataset_cfg: Config, featurizer: Featurizer, collator: Collator) -> None:
        super(DefaultDataModule, self).__init__()
        train = DATASET_REGISTRY[task][dataset_cfg.name](dataset_cfg, featurizer, 'val', False)
        valid = DATASET_REGISTRY[task][dataset_cfg.name](dataset_cfg, featurizer, 'val', True)
        test = DATASET_REGISTRY[task][dataset_cfg.name](dataset_cfg, featurizer, 'val', True)
        # print(len(test))
        # print(train[0])
        # train, valid, test = dataset.split()
        # print(train[0])
        self.train_loader = DataLoader(
            dataset=train, 
            batch_size=dataset_cfg.batch_size_train, 
            shuffle=True, 
            num_workers=dataset_cfg.num_workers,
            collate_fn=collator
        )

        if valid is not None:
            self.valid_loader = DataLoader(
                dataset=valid,
                batch_size=dataset_cfg.batch_size_eval,
                shuffle=False,
                num_workers=dataset_cfg.num_workers,
                collate_fn=collator,
            )
            
            self.test_loader = DataLoader(
                dataset=test,
                batch_size=dataset_cfg.batch_size_eval,
                shuffle=False,
                num_workers=dataset_cfg.num_workers,
                collate_fn=collator,
            )

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return self.train_loader

    def val_dataloader(self) -> EVAL_DATALOADERS:
        return self.valid_loader

    def test_dataloader(self) -> EVAL_DATALOADERS:
        return self.test_loader

# class DefaultModelWrapper(ModelWrapper):
#     def __init__(self, task: str, model_cfg: Config, train_cfg: Config, val_output_dir: str) -> None:
#         super().__init__()
#         self.model_cfg = model_cfg
#         self.train_cfg = train_cfg
#         self.val_output_dir = val_output_dir
#         if getattr(model_cfg, 'pretrained', ''):
#             self.model = MODEL_REGISTRY[task][model_cfg.name].from_pretrained(model_cfg)
#         else:
#             self.model = MODEL_REGISTRY[task][model_cfg.name](model_cfg)
#         self.val_acc = torchmetrics.Accuracy(task="multiclass", num_classes=2)
#         # self.model.configure_task(task)

#     def get_featurizer(self) -> Tuple[Featurizer, Collator]:
#         return self.model.get_featurizer()

#     def forward(self, batch: Dict[str, Any]):
#         return self.model(**batch)

#     def predict(self, batch: Dict[str, Any]):
#         return self.model.predict(**batch)

#     def training_step(self, batch: Dict[str, Any], batch_idx: int) -> STEP_OUTPUT:
#         loss_dict = self.model(**batch)
#         loss_dict = {f"train/{k}": v for k, v in loss_dict.items() if k=='matching_loss' or k=='molecule_loss'}
#         self.log_dict(loss_dict, batch_size=self.train_cfg.batch_size, sync_dist=True, prog_bar=True, logger=True)
#         return loss_dict["train/matching_loss"]  + loss_dict["train/molecule_loss"] 
    
#     def validation_step(self, batch: Dict[str, Any], batch_idx: int, *args, **kwargs) -> Optional[STEP_OUTPUT]:
#         # predict_dict = self.model.predict(**batch)
#         predict_dict = self.model(**batch)
#         # self.log("unmatch_score", predict_dict["match_score"][0][0], sync_dist=True, prog_bar=True, logger=True)
#         # self.log("match_score", predict_dict["match_score"][0][1], sync_dist=True, prog_bar=True, logger=True)
        
#         probs = torch.nn.Softmax(dim=-1)(predict_dict["match_predict"])  # 仅验证时加 Softmax
#         pred_labels = torch.argmax(probs, dim=-1)
#         y = predict_dict['match_label']
#         predict_dict = {f"valid/{k}": v for k, v in predict_dict.items() if k=='matching_loss'}
#         self.log_dict(predict_dict, batch_size=self.train_cfg.batch_size, sync_dist=True, prog_bar=True, logger=True)
#         self.val_acc.update(pred_labels, y)  
#         return pred_labels, y
    
#     def on_validation_epoch_end(self, 
#     ):
#         acc = self.val_acc.compute()         # 一键算出准确率
#         self.log_dict({"val_acc": acc}, sync_dist=True, prog_bar=True, logger=True)
#         self.val_acc.reset()  

#         output_txt_path = os.path.join(self.val_output_dir,  "outputs.txt")
#         if not os.path.exists(output_txt_path):
#             with open(output_txt_path, "a") as f:
#                 f.write("Epoch\tACC\n")
#                 f.write(f"{self.current_epoch}\t{acc:.4}\n")
#         else:
#             with open(output_txt_path, "a") as f:
#                 f.write(f"{self.current_epoch}\t{acc:.4f}\n")

#     def test_step(self, batch: Dict[str, Any], batch_idx: int, *args, **kwargs) -> Optional[STEP_OUTPUT]:
#         return self.model.predict(**batch)

#     def configure_optimizers(self) -> Any:
#         # return torch.optim.Adam(self.parameters(), lr=1e-4)
#         # if self.train_cfg.optimizer.name == "adam":
#         # mol_params = list(self.model.mol_structure_encoder.parameters())

#         self.optimizer = DeepSpeedCPUAdam(
#                 # [
#                 #     {"params": mol_params, "lr": 1e-7},   
#                 # ],
#                 self.model.parameters(),
#                 lr=self.train_cfg.optimizer.lr,
#                 weight_decay=self.train_cfg.optimizer.weight_decay,
#                 betas=(
#                     getattr(self.train_cfg.optimizer, "beta1", 0.9), 
#                     getattr(self.train_cfg.optimizer, "beta2", 0.999),
#                 )
#             )    
#         # self.scheduler = LinearLR(
#         #     self.optimizer,
#         #     start_factor=1e-10,  
#         #     end_factor=1.0,
#         #     total_iters=self.train_cfg.optimizer.warmup_steps,
#         # )

#         # return [self.optimizer], [{"scheduler": self.scheduler, "interval": "step", "frequency": 1}]
#         return self.optimizer
