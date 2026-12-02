# import pdb
from abc import ABC, abstractmethod
# from typing import Dict, Optional, Union

# from pytorch_lightning.strategies import FSDPStrategy, DeepSpeedStrategy
# from torch.distributed.fsdp import ShardingStrategy
# from transformers import Qwen2Model, Qwen2ForCausalLM
# from typing_extensions import Any

import argparse
# from absl import logging
import datetime
import logging
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
import deepspeed
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# from pytorch_lightning.loggers import WandbLogger
import pytz
import torch
from tqdm import tqdm

# from OpenBioMed.open_biomed.core.tool import Tool
# from OpenBioMed.open_biomed.data import Molecule, Protein, Pocket
from tasks import TASK_REGISTRY
from pytorch_lightning.strategies import DeepSpeedStrategy, FSDPStrategy
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from utils.callbacks import RecoverCallback, GradientClip
from utils.config import Config, Struct, merge_config
from dataset.molecule_captioning_dataset import MolQwenFeaturizer, MolQwenCollator
from functools import partial
# from utils.distributed import setup_outputs_for_distributed

# os.environ["RANK"] = "0"
# os.environ["LOCAL_RANK"] = "0"
# os.environ["WORLD_SIZE"] = "4"  # 总进程数=1（单进程）
# # # DeepSpeed 单进程模式：禁用多进程启动器
# # os.environ["DEEPSPEED_LAUNCHER"] = "none"
# # 分布式主节点地址/端口（单进程也需设置，避免初始化报错）
# os.environ["MASTER_ADDR"] = "127.0.0.1"
# os.environ["MASTER_PORT"] = "29500"

logging_level = {
    "info": logging.INFO,
    "debug": logging.DEBUG,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "fatal": logging.FATAL,
}

class Model(pl.LightningModule):
    def __init__(self):
        super().__init__()
        # 不要在这里构造大参数！
        pass

class Pipeline(ABC):
    def __init__(self) -> None:
        pass

    @abstractmethod
    def setup_infra(self) -> None:
        # Configure basic utilities such as logging and creating output directories
        raise NotImplementedError

class TrainValPipeline(Pipeline):
    def __init__(self, config) -> None:
        super(TrainValPipeline, self).__init__()

        self.cfg = config

        # Prepare task (molecule_text_translation and text_guided_molecule_generation)
        if self.cfg.task not in TASK_REGISTRY:
            raise NotImplementedError(f"{self.cfg.task} has not been implemented! Current tasks are {[task for task in TASK_REGISTRY.keys()]}")
        self.task = TASK_REGISTRY[self.cfg.task]
        self.cfg.train.monitor = self.task.get_monitor_cfg()

        self.setup_infra()

       
        # Prepare model
        # NOTE: the model should be prepared in advance for featurizers and collators
        # self.setup_model()
        self.setup_model()

         # # Prepare dataloaders
        self.setup_data()

    def setup_infra(self) -> None:
        #Setup path
        project_name = "-".join([self.cfg.task, self.cfg.model.name, self.cfg.dataset.name])
        accounting_dir = os.path.join("./logs", self.cfg.task, f"{self.cfg.model.name}-{self.cfg.dataset.name}",
                                      self.cfg.exp_name)
        if self.cfg.empty_folder:
            os.system(f"rm -r {accounting_dir}")
        if not os.path.exists(accounting_dir):
            os.makedirs(accounting_dir, exist_ok=True)
        dump_config_path = os.path.join(accounting_dir, "config.yaml")
        checkpoint_dir = os.path.join(accounting_dir, "checkpoints")
        val_output_dir = os.path.join(accounting_dir, "val_outputs")
        test_output_dir = os.path.join(accounting_dir, "test_outputs")
        if not os.path.exists(val_output_dir):
            os.makedirs(val_output_dir, exist_ok=True)
        if not os.path.exists(test_output_dir):
            os.makedirs(test_output_dir, exist_ok=True)
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir, exist_ok=True)
        accounting_cfg = {
            "dir": accounting_dir,
            "project_name": project_name,
            "dump_config_path": dump_config_path,
            "checkpoint_dir": checkpoint_dir,
            "val_output_dir": val_output_dir,
            "test_output_dir": test_output_dir,
        }
        self.cfg.accounting = Struct(**accounting_cfg)
        if not self.cfg.test_only:
            self.cfg.save2yaml(os.path.join(accounting_dir, "config.yaml"))

        # Setup seed
        pl.seed_everything(self.cfg.seed, workers=True)

        # Setup parallel training
        self.cfg.train.distributed = self.cfg.train.num_gpus > 1
        # if self.cfg.train.distributed:
        #     local_rank = int(os.environ["RANK"])
        #     setup_outputs_for_distributed(local_rank == 0, self.cfg)

        # Setup logging
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt=f'{datetime.datetime.now(pytz.timezone("Asia/Shanghai")).strftime("%Y-%m-%d-%H:%M:%S")}',
            level=logging_level[self.cfg.logging_level],
        )
        # if self.cfg.wandb_resume_id is not None:
        #     self.wandb_logger = WandbLogger(
        #         id=self.cfg.tawandb_resume_id,
        #         project=self.project_name,
        #         offline=not self.cfg.wandb,
        #         save_dir=self.cfg.accounting.dir,
        #         resume='must',
        #     )
        # else:
        #     # Start a new run
        #     self.wandb_logger = WandbLogger(
        #         name=f"{self.cfg.task}"
        #              + f'_{datetime.datetime.now(pytz.timezone("Asia/Shanghai")).strftime("%Y-%m-%d-%H:%M:%S")}',
        #         offline=not self.cfg.wandb,
        #         save_dir=self.cfg.accounting.dir,
        #     )
        # self.wandb_logger.log_hyperparams(self.cfg.todict())
        logging.info(f"The config of this process is:\n{self.cfg}")

    def setup_data(self) -> None:
        logging.info('Preparing data...')
        self.datamodule = self.task.get_datamodule(
            self.cfg.dataset,
            MolQwenFeaturizer(llama_tokenizer=self.cfg.model.llm.model_name_or_path,is_same_smiles=self.cfg.dataset.is_same_smiles, text_max_length=self.cfg.model.llm.max_length),
            MolQwenCollator(llm_tokenizer_path=self.cfg.model.llm.model_name_or_path)
        )
        logging.info('Data preparation finished!')

    def setup_model(self) -> None:
        # deepspeed_strategy = DeepSpeedStrategy(
        #     # 1. ZeRO 内存优化配置（根据显存压力选择阶段）
        #     zero_optimization={
        #         "stage": 3,  # ZeRO 3 阶段（参数/梯度/优化器状态全分片，显存占用最低）
        #         "offload_optimizer": {  # 优化器状态卸载到 CPU（进一步降低 GPU 显存）
        #             "device": "cpu"
        #         },
        #         "offload_param": {  # 参数卸载到 CPU（可选，显存极紧张时启用）
        #             "device": "cpu",
        #             "optimizer_states_offload_params": {"pin_memory": False}  # 禁用CPU内存锁定
        #         },
        #         "overlap_comm": False,  # 通信与计算重叠（提升速度）
        #         "contiguous_gradients": True,  # 连续梯度（减少内存碎片）
        #         "activation_checkpointing": True,  # 激活值检查点（降激活显存）
        #         "allgather_bucket_size": 1e8,  # 通信桶大小（根据显存调整，默认即可）
        #         "reduce_bucket_size": 1e8,
        #     },
        #     # 关键：指定单卡 batch size（避免全局内存溢出）
        #     logging_batch_size_per_gpu=self.cfg.train.batch_size / 4,
        # )
        
        self.model = self.task.get_model_wrapper(self.cfg.model, self.cfg.train, self.cfg.accounting.val_output_dir)
        # print(self.model)

    def run(self) -> None:
        num_test_repeats = getattr(self.cfg.evaluation, "num_test_repeats", 1)

        # lr_logger = LearningRateMonitor()
        # logger = CSVLogger(save_dir="logs", name="my_exp") 
        try:
            max_grad_norm = float(self.cfg.train.max_grad_norm)
        except ValueError:
            max_grad_norm = self.cfg.train.max_grad_norm

        # checkpoint_callback = ModelCheckpoint(
        #     monitor=self.cfg.train.monitor.name,
        #     every_n_epochs=self.cfg.train.ckpt_freq,
        #     dirpath=self.cfg.accounting.checkpoint_dir,
        #     filename="epoch{epoch:02d}" + self.cfg.train.monitor.output_str,
        #     save_top_k=self.cfg.train.save_top_k,
        #     mode=self.cfg.train.monitor.mode,
        #     auto_insert_metric_name=False,
        #     save_last=True
        # )
       
        ckpt_cb = ModelCheckpoint(
            dirpath=self.cfg.accounting.checkpoint_dir,          # 保存目录
            filename="best-{epoch:02d}-{val_loss:.3f}",
            monitor="valid/matching_loss",  
            # filename='last',
            # save_last=True,           # 同时保存最新一份
            mode="min",              
            save_top_k=1,             # 只留最佳 1 个
            verbose=True
        )

        early_stop_cb = EarlyStopping(
            monitor="valid/matching_loss",
            mode="min",
            patience=20,               # 容忍轮数
            verbose=True,
            strict=True               # 若没发现 monitor 字段就抛异常
        )
        # self.model = FSDP(
        #     self.model,
        #     use_orig_params=True,                         # 兼容 load_state_dict
        # )  

        trainer = pl.Trainer(
            accelerator="gpu",
            default_root_dir=self.cfg.accounting.dir,
            max_epochs=self.cfg.train.max_epochs,
            check_val_every_n_epoch=self.cfg.train.ckpt_freq,
            # devices=self.cfg.train.num_gpus,
            devices=6,
            strategy=DeepSpeedStrategy(
                stage=2,                            
                offload_optimizer=True,             
                offload_parameters=False,            
            ),
            # strategy=DeepSpeedStrategy(config=ds_config),
            # accumulate_grad_batches=8,               # 全局 batch 不变
            inference_mode=not self.cfg.test_only,
            num_sanity_val_steps=0,
            log_every_n_steps=self.cfg.train.log_interval,
            # callbacks=[
            #               RecoverCallback(
            #                   latest_ckpt=os.path.join(self.cfg.accounting.checkpoint_dir, "last.ckpt"),
            #                   resume=self.cfg.train.resume,
            #                   recover_trigger_loss=1e7,
            #               ),
            #               GradientClip(max_grad_norm=max_grad_norm),
            #               checkpoint_callback,
            #               lr_logger,
            #           ] + [self.task.get_callbacks()],
            callbacks=[ckpt_cb, early_stop_cb],
            precision="bf16-mixed",  # 或 "16-mixed"，需确保模型支持
        )
        
        self.model.setup(stage="fit")
        if not self.cfg.test_only:
            # self.check_uniform_dtype(self.model.model, torch.bfloat16)
            
            self.model.train_cfg.max_iters = len(self.datamodule.train_dataloader()) * self.cfg.train.max_epochs
            trainer.fit(self.model, train_dataloaders=self.datamodule.train_dataloader(), val_dataloaders=self.datamodule.val_dataloader())
            # ckpt_path can be 'best', 'last', or a specific path
            if self.cfg.evaluation.ckpt_path == "best":
                ckpt_path = self.ckpt_cb.best_model_path
            elif self.cfg.evaluation.ckpt_path == "last":
                ckpt_path = os.path.join(self.cfg.accounting.checkpoint_dir, "last.ckpt")
            else:
                ckpt_path = self.cfg.evaluation.ckpt_path
        else:
            ckpt_path = self.cfg.evaluation.ckpt_path
            trainer.test(self.model, dataloaders=self.datamodule.test_dataloader(), ckpt_path=ckpt_path)

        # # TODO: implement parallel testing on multiple gpus
        # if num_test_repeats > 1:
        #     # NOTE: for multiple repeats, the results should be averaged over all repeats in ValidationCallback
        #     for i in range(num_test_repeats):
        #         logging.info(f"Testing the {i}-th repeat...")
        #         cur_result = \
        #         trainer.test(self.model, dataloaders=self.datamodule.test_dataloader(), ckpt_path=ckpt_path)[0]
        #     print("Overall results:", cur_result)
        # else:
        #     trainer.test(self.model, dataloaders=self.datamodule.test_dataloader(), ckpt_path=ckpt_path)

