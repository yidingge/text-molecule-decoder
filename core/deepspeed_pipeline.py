import datetime
import json
import logging
import os
from typing import Any, Dict

import pandas as pd

import numpy as np

from safetensors.torch import save_file
import deepspeed
import pytorch_lightning as pl
import pytz
import torch
from deepspeed import comm as dist

from utils.config import Struct
from sklearn.metrics import roc_auc_score
import evaluate



# logging_level = {
#     "info": logging.INFO,
#     "debug": logging.DEBUG,
#     "warning": logging.WARNING,
#     "error": logging.ERROR,
#     "fatal": logging.FATAL,
# }

#testcsv = pd.read_csv("/data/zhangyiding/text-molecule/molqwen/one_phase_test_data/age_data/test_fold_2.csv")
#testlabel = testcsv.iloc[:, 2].values
#testlabel = 1 - testlabel

#testlabel = torch.tensor(testlabel, dtype=torch.long)

#testlabel = testlabel[3:]
def save_state_dict_safe(state_dict, save_path):
    """断开共享内存后保存"""
    # 创建新的 state_dict，所有 tensor 都 clone 以断开共享
    filtered_state_dict = {}
    for key, tensor in state_dict.items():
        # .clone().contiguous() 确保内存独立且连续
        filtered_state_dict[key] = tensor.clone().contiguous()
    
    save_file(filtered_state_dict, save_path)


class DeepSpeedTrainValPipeline:
    """
    功能与 TrainValPipeline 尽量保持一致，但是不使用 pytorch lighting
    """

    def __init__(self, config) -> None:
        super(DeepSpeedTrainValPipeline, self).__init__()

        self.cfg = config

        # 延迟导入以避免循环依赖
        from tasks import TASK_REGISTRY

        if self.cfg.task not in TASK_REGISTRY:
            raise NotImplementedError(
                f"{self.cfg.task} has not been implemented! "
                f"Current tasks are {[task for task in TASK_REGISTRY.keys()]}"
            )
        self.task = TASK_REGISTRY[self.cfg.task]
        self.cfg.train.monitor = self.task.get_monitor_cfg()

        # 初始化早停状态
        self.best_val_loss = float('inf')
        self.early_stop_wait_count = 0
        self.early_stop_patience = 5
        self.best_checkpoint_tag = None
        # self.setup_infra()

        # 初始化 DeepSpeed 分布式
        deepspeed.init_distributed()
        if dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0

        self.logger = self.setup_logging(rank)

         # # Prepare dataloaders and model
        self.setup_data()
        self.setup_model()
    
    def setup_logging(self, rank, log_dir='./logs'):
        """只在 rank 0 写入文件，所有 rank都打印到控制台"""
        
        # 创建 logger
        logger = logging.getLogger('train_logger')
        logger.setLevel(logging.INFO)
        
        # 格式化器
        formatter = logging.Formatter(
            f'[Rank{rank}] %(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # 清除旧 handlers
        logger.handlers.clear()
        
        # Rank 0 写入文件（避免多进程写同一文件冲突）
        if rank == 0:
            os.makedirs(log_dir, exist_ok=True)
            file_handler = logging.FileHandler(
                os.path.join(log_dir, 'train_val.log'),
                encoding='utf-8',
                mode='w'  # 训练重新开始时用 'w'，恢复训练用 'a'
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        # 所有 rank 都输出到控制台（可加此条件：if rank == 0）
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logger


    def setup_data(self) -> None:
        # 延迟导入以避免循环依赖
        from dataset.molecule_captioning_dataset import MolQwenCollator, MolQwenFeaturizer

        self.logger.info('Preparing data...')
        self.datamodule = self.task.get_datamodule(
            self.cfg.dataset,
            MolQwenFeaturizer(
                llm_encoder_tokenizer=self.cfg.model.llm_encoder.model_name_or_path,
                llm_decoder_tokenizer=self.cfg.model.llm_decoder.model_name_or_path,
                is_same_smiles=self.cfg.dataset.is_same_smiles,
                text_max_length=self.cfg.model.llm_encoder.max_length
            ),
            MolQwenCollator(llm_encoder_tokenizer_path=self.cfg.model.llm_encoder.model_name_or_path, llm_decoder_tokenizer_path=self.cfg.model.llm_decoder.model_name_or_path,  text_max_length=self.cfg.model.llm_encoder.max_length)
        )
        self.logger.info('Data preparation finished!')

    def setup_model(self) -> None:
        """
        设置模型：创建模型、初始化 DeepSpeed engine
        """
        # 延迟导入以避免循环依赖
        from models.molqwen import MolQwen

        # # 初始化 DeepSpeed 分布式
        # deepspeed.init_distributed()

        # 创建模型（非 Lightning 包装器）
        self.model = MolQwen(self.cfg.model)
        ds_config_path = os.environ.get("DS_CONFIG", "configs/deepspeed/ds_stage3_bf16.json")
     
        self.model.init_llm_encoder_deepspeed(ds_config_path)
        self.model.init_llm_decoder_deepspeed(ds_config_path)
    

        # 计算 max_iters（需要在 _build_ds_config 之前）
        train_loader = self.datamodule.train_dataloader()
        self.max_iters = len(train_loader) * self.cfg.train.max_epochs

        # 构建 DeepSpeed 配置（可以使用 self.max_iters）
        ds_cfg = self._build_ds_config(ds_config_path)

        # 初始化 DeepSpeed engine
        self.model_engine, optimizer, _, _ = deepspeed.initialize(
            model=self.model,
            model_parameters=self.model.parameters(),
            config=ds_cfg,
        )

        # 获取设备和 rank
        self.device = self.model_engine.device
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        # 调用 model.setup (如果支持)
        if hasattr(self.model, 'setup'):
            self.model.setup(stage="fit")

        self.logger.info(f"Model setup completed. Max iterations: {self.max_iters}")

    def _build_ds_config(self, ds_config_path: str) -> Dict[str, Any]:
        """
        构建 DeepSpeed 配置

        从配置文件加载并根据当前设置调整参数
        """
        with open(ds_config_path, "r") as f:
            ds_cfg = json.load(f)

        # 设置 batch size 和梯度累积
        micro_bs = int(getattr(self.cfg.train, "batch_size", 1))
        gas = int(getattr(getattr(self.cfg.train, "optimizer", None), "gradient_accumulation_steps", 8) or 8)
        world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))

        ds_cfg["train_micro_batch_size_per_gpu"] = micro_bs
        ds_cfg["gradient_accumulation_steps"] = gas
        ds_cfg["train_batch_size"] = micro_bs * gas * world_size

        # 填充 optimizer 中缺省的参数
        if "optimizer" in ds_cfg:
            opt_params = ds_cfg["optimizer"].get("params", {})

            if "lr" not in opt_params:
                opt_params["lr"] = float(getattr(self.cfg.train.optimizer, "lr", 1e-4))

            if "weight_decay" not in opt_params:
                opt_params["weight_decay"] = float(getattr(self.cfg.train.optimizer, "weight_decay", 0.01))

            # 处理可选的 beta 参数
            beta1 = getattr(self.cfg.train.optimizer, "beta1", None)
            beta2 = getattr(self.cfg.train.optimizer, "beta2", None)
            if beta1 is not None or beta2 is not None:
                opt_params["betas"] = [
                    float(beta1) if beta1 is not None else 0.9,
                    float(beta2) if beta2 is not None else 0.999
                ]

        # 填充 scheduler 中缺省的参数
        if "scheduler" in ds_cfg:
            sched_params = ds_cfg["scheduler"].get("params", {})

            if "warmup_max_lr" not in sched_params:
                sched_params["warmup_max_lr"] = float(getattr(self.cfg.train.optimizer, "lr", 1e-4))

            if "warmup_num_steps" not in sched_params:
                sched_params["warmup_num_steps"] = int(getattr(self.cfg.train.optimizer, "warmup_steps", 2000))

            if "total_num_steps" not in sched_params:
                # 使用 self.max_iters（在 setup_model 中已计算）
                sched_params["total_num_steps"] = self.max_iters
        return ds_cfg
    

    def _move_to_device(self, obj: Any, device: torch.device) -> Any:
        """
        将数据移动到指定设备

        递归处理 tensor、dict、list、tuple
        """
        if torch.is_tensor(obj):
            return obj.to(device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self._move_to_device(v, device) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            t = [self._move_to_device(v, device) for v in obj]
            return type(obj)(t)
        return obj

    def train_epoch(self, epoch: int) -> None:
        """
        训练一个 epoch

        Args:
            epoch: 当前 epoch 编号（从 0 开始）
        """
        self.model_engine.train()
        train_loader = self.datamodule.train_dataloader()
        log_interval = self.cfg.train.log_interval

        for step, batch in enumerate(train_loader):
            # 移动数据到设备
            # if step >=1:
            #     break
            batch = self._move_to_device(batch, self.device)

            # 前向传播
            out = self.model_engine(**batch)
            loss = out["molecule_loss"] + out["decoder_loss"]

            # 反向传播和优化
            self.model_engine.backward(loss)
            self.model_engine.step()

            # 日志记录（仅 rank 0）
            if self.rank == 0 and step % log_interval == 0:
                self.logger.info(f"[epoch={epoch} step={step}] loss={loss.item():.6f}")

    def validate(self, epoch: int) -> float:
        """
        验证循环

        Args:
            epoch: 当前 epoch 编号

        Returns:
            验证损失（valid/matching_loss）
        """
        self.model_engine.eval()
        val_loader = self.datamodule.val_dataloader()
        total_samples, total_molecule_loss, total_decoder_loss = 0, 0, 0 
        logits_predictmat = []
        with torch.no_grad():
            for batch in val_loader:
                # 移动数据到设备
                batch = self._move_to_device(batch, self.device)

                # 前向传播
                out = self.model_engine(**batch)
                molecule_loss = out["molecule_loss"] 
                decoder_loss = out["decoder_loss"]
                output_logits = out["logits"]

                # 累积损失和样本数
                # if batch.get("label") is not None:
                #     input_ids = batch["label"]
                # elif batch.get("smiles_input_ids") is not None:
                #     input_ids = batch["smiles_input_ids"]
                # else:
                #     raise ValueError(
                #         f"Batch has no valid input_ids keys: {batch.keys()}"
                #     )

                batch_size = output_logits.size(0)
                total_molecule_loss += molecule_loss.item() 
                total_decoder_loss += decoder_loss.item()            
                total_samples += batch_size
                logits_predictmat.append(output_logits)
                               
        # 分布式聚合
        total_decoder_loss_tensor = torch.tensor(total_decoder_loss, device=self.device)
        total_molecule_loss_tensor = torch.tensor(total_molecule_loss, device=self.device)
        total_samples_tensor = torch.tensor(total_samples, device=self.device)
        
        

        if dist.is_initialized():
            dist.all_reduce(total_decoder_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_molecule_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)

        # 计算平均损失
        avg_decoder_loss = (total_decoder_loss_tensor / total_samples_tensor).item()
        avg_molecule_loss = (total_molecule_loss_tensor / total_samples_tensor).item()
        
        # 日志记录（仅 rank 0）
        if self.rank == 0:
            self.logger.info(f"[epoch={epoch}] valid/decoder_loss={avg_decoder_loss:.6f} valid/molecule_loss={avg_molecule_loss:.6f}")

        return avg_molecule_loss, avg_decoder_loss, logits_predictmat
    
    def testsetp(self, epoch: int) -> float:
        """
        test循环

        Args:
            epoch: 当前 epoch 编号

        Returns:
            test损失（valid/matching_loss）
        """
        self.model_engine.eval()
        val_loader = self.datamodule.test_dataloader()

        total_loss = 0.0
        total_samples = 0
        
        #match_predictlist = []
        
        match_predictmat = []
        match_labelmat = []
        

        with torch.no_grad():
            for batch in val_loader:
                # 移动数据到设备
                batch = self._move_to_device(batch, self.device)

                # 前向传播
                out = self.model_engine(**batch)
                matching_loss = out["matching_loss"]
                pred_class = out["pred_class"]
                match_label = out["match_label"]

                # 累积损失和样本数
                if batch.get("label") is not None:
                    input_ids = batch["label"]
                elif batch.get("smiles_input_ids") is not None:
                    input_ids = batch["smiles_input_ids"]
                else:
                    raise ValueError(
                        f"Batch has no valid input_ids keys: {batch.keys()}"
                    )

                batch_size = input_ids.size(0)
                
                total_loss += matching_loss.item() * batch_size
                
                total_samples += batch_size
                match_predictmat.append(pred_class)
                match_labelmat.append(match_label)

        # 分布式聚合
        total_loss_tensor = torch.tensor(total_loss, device=self.device)
        total_samples_tensor = torch.tensor(total_samples, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)

        # 计算平均损失
        avg_loss = (total_loss_tensor / total_samples_tensor).item()
        # 日志记录（仅 rank 0）
        if self.rank == 0:
            self.logger.info(f"[epoch={epoch}] test/matching_loss={avg_loss:.6f}")
        return avg_loss, match_predictmat, match_labelmat

    def _should_stop_early(self, val_loss: float) -> tuple:
        """
        判断是否应该早停

        Args:
            val_loss: 当前验证损失

        Returns:
            (should_stop, is_best): 是否应该停止训练，是否是最佳模型
        """
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.early_stop_wait_count = 0
            return False, True  # 不停止，是最佳模型
        else:
            self.early_stop_wait_count += 1
            if self.early_stop_wait_count >= self.early_stop_patience:
                return True, False  # 停止训练，不是最佳模型
            return False, False  # 不停止，不是最佳模型

    def save_molqwen_checkpoint(self, model_engine, max_shard_size="5GB"):
        """
        保存 MolQwen：Qwen 部分用 HF 格式，自定义部分用 safetensors/bin
        """
        output_dir = self.cfg.accounting.checkpoint_dir
        # ZeRO-3: 所有 rank 参与收集，只有 rank 0 获得完整 state_dict
        full_state_dict = model_engine._zero3_consolidated_16bit_state_dict()
        rank = torch.distributed.get_rank()
        
        if rank == 0:
            os.makedirs(output_dir, exist_ok=True)
            # 获取模型引用
            model = model_engine.module  # 这是你的 MolQwen 实例
            # --- 第 1 步：分离 state_dict ---
            qwen_state_dict = {}
            custom_state_dict = {}
            
            # 假设你的 MolQwen 中 Qwen 保存在 self.qwen 或 self.base_model
            qwen_prefix = "llm_decoder."  # 根据你的实际属性名调整，也可能是 "base_model." 或 "model."
            qwen_prefix_not = "llm_encoder."
            for key, value in full_state_dict.items():
                if key.startswith(qwen_prefix):
                    # 去掉前缀，得到 HF 标准的 key（如 "layers.0.attn.q_proj.weight"）
                    new_key = key[len(qwen_prefix):]
                    qwen_state_dict[new_key] = value
                elif key.startswith(qwen_prefix_not):
                    continue
                else:    
                    custom_state_dict[key] = value
            
            # --- 第 2 步：保存 Qwen（HF 格式）---
            decoder_output_dir = os.path.join(output_dir, "decoder_model")
            os.makedirs(decoder_output_dir, exist_ok=True)
            
            # 直接用 Qwen 实例的 save_pretrained
            if hasattr(model, 'llm_decoder') and hasattr(model.llm_decoder, 'save_pretrained'):
                model.llm_decoder.save_pretrained(
                    decoder_output_dir,
                    state_dict=qwen_state_dict,
                    safe_serialization=True,
                    max_shard_size=max_shard_size
                )
            else:   
                save_state_dict_safe(qwen_state_dict, os.path.join(decoder_output_dir, "model.safetensors"))
                if hasattr(model, 'llm_decoder') and hasattr(model.llm_decoder, 'config'):
                    model.llm_decoder.config.save_pretrained(decoder_output_dir)
            
           
            custom_path = os.path.join(output_dir, "custom_modules.safetensors")
            save_state_dict_safe(custom_state_dict, custom_path)
            
            config = {
                "model_type": "molqwen",  # 自定义标识
                "llm_decoder": "decoder_model",  # 指向 HF 模型的相对路径
                "custom_modules_file": "custom_modules.safetensors",
                "custom_modules_keys": list(custom_state_dict.keys()),  # 记录有哪些自定义层
                # 其他超参数（如自定义模块的 hidden_size, num_layers 等）
                # "molqwen_config": {
                #     "chem_dim": getattr(model, 'chem_dim', None),
                #     "fusion_type": getattr(model, 'fusion_type', 'add'),
                #     # ...
                # }
            }
            
            with open(os.path.join(output_dir, "molqwen_config.json"), "w") as f:
                json.dump(config, f, indent=2)
            
            self.logger.info(f"Model saved to {output_dir}")
        
        torch.distributed.barrier()

    def load_checkpoint(self, ckpt_path: str) -> None:
        """
        加载检查点（用于测试模式）

        Args:
            ckpt_path: 检查点路径（"best" 或目录路径）
        """
        checkpoint_dir = self.cfg.accounting.checkpoint_dir

        if ckpt_path == "best":
            # 查找最新的检查点
            if self.best_checkpoint_tag is not None:
                tag = self.best_checkpoint_tag
            else:
                # 查找目录下的检查点
                ckpt_dirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("best-")]
                if not ckpt_dirs:
                    raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
                tag = sorted(ckpt_dirs)[-1]  # 使用最新的
        else:
            # 使用指定的路径
            tag = os.path.basename(ckpt_path)

        # 加载检查点
        load_dir = checkpoint_dir
        self.model_engine.load_checkpoint(load_dir, tag)

        if self.rank == 0:
            self.logger.info(f"Loaded checkpoint: {load_dir}/{tag}/")

    def run(self) -> None:
        """
        主训练循环
        """
        if self.cfg.test_only:
            # 测试模式
            ckpt_path = self.cfg.evaluation.ckpt_path
            self.load_checkpoint(ckpt_path)
            # TODO: 实现测试逻辑，这里原本的代码没有测试，保持一致
            self.logger.info("Test mode not implemented yet")
            return

        # 训练模式
        max_epochs = self.cfg.train.max_epochs
        best_decoder_loss = 1000       
        stop = 0
        if self.rank == 0:
            self.logger.info(f"Starting training for {max_epochs} epochs")

        for epoch in range(max_epochs):
            self.train_epoch(epoch) 
            if epoch %10 == 0:
                molecule_loss, decoder_loss, logits_predictmat = self.validate(epoch)
                if best_decoder_loss > decoder_loss:
                    print("开始保存模型")
                    self.save_molqwen_checkpoint(self.model_engine)


           
