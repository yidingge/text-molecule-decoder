import datetime
import gc
import pdb
import random
from typing import Any, Dict, List, Optional, Tuple, Literal
from typing_extensions import Self
from models.molecule.smiles import SmilesMolbertModel
from pytorch_lightning import LightningModule
import logging

import contextlib

import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn
import re
import os
# from transformers import PreTrainedTokenizer, DataCollatorWithPadding, EsmModel, EsmConfig, EsmTokenizer, \
#     LlamaTokenizer, LlamaConfig, AutoTokenizer, Qwen2ForCausalLM, Qwen2Config
from transformers import AutoModel, AutoConfig, AutoModelForCausalLM

# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# from peft.tuners.lora import LoraLayer
# from dataset.molecule_captioning_dataset import MolQwenFeaturizer, MolQwenCollator

# from accelerate import Accelerator
# from accelerate.utils import set_seed
# from accelerate import init_empty_weights, load_checkpoint_and_dispatch
# from accelerate.utils import get_balanced_memory

from data import Molecule, Protein, Text
from models.base_model import BaseModel
from models.functional_model import ChatModel
# from models.molecule.smiles import SmilesMolbertModel
from utils.collator import Collator, MolbertCollator
from utils.config import Config
from utils.featurizer.featurizer import Featurizer, Featurized, ProteinTransformersFeaturizer
# from tasks.multi_modal_tasks.molecule_text_translation import MoleculeCaptioning
# from utils.featurizer.molbert_featurizer import MolBertFeaturizer
# # from utils.mol_featurizer import MolGraphFeaturizer

# from utils.featurizer.molfeaturizer import SmilesIndexFeaturizer
# from utils.lm_utils import get_seq_lengths


# class MolQwenFeaturizer(Featurizer):
#     def __init__(self,
#         molecule_max_atoms: int=128,
#         llama_tokenizer: str=None,
#         text_max_length: int=256,
#         is_same_smiles: bool=False
#     ) -> None:
#         super().__init__()
#         single_seq_len, total_seq_len = get_seq_lengths(molecule_max_atoms, is_same_smiles)
#         self.molecule_featurizer = SmilesIndexFeaturizer.bert_smiles_index_featurizer(total_seq_len)

#         # esm_tokenizer = EsmTokenizer.from_pretrained(esm_tokenizer)
#         # self.protein_featurizer = ProteinTransformersFeaturizer(esm_tokenizer, protein_max_length)
#         self.llm_tokenizer = AutoTokenizer.from_pretrained(llama_tokenizer, model_max_length=text_max_length, truncation=True, truncation_side="left")

#         self.molecule_max_atoms = molecule_max_atoms
    
#     def __call__(self, input: Dict[str, torch.Tensor]=dict(),
#                  category: Dict[str, torch.Tensor]=dict(),
#                 #  molecule: List[Molecule]=[],
#                 #  protein: List[Protein]=[],
#                  text: Text=None,
#                  valid: bool=True,
#                  label: int=1,
#                  mole_diff: int=0,
#                  text_diff: int=0) -> Dict[str, Any]:
#         text = text.str
#         # featurized_molecule = [self.molecule_featurizer(mol) for mol in molecule]
#         featurized_molecule = input
#         # featurized_protein = [self.protein_featurizer(prot) for prot in protein] 
#         # cur_mol, cur_prot = 0, 0
        
#         all_tokens = []
#         pattern = re.compile("<moleculeHere>|<proteinHere>")
#         p_text = pattern.split(text)
#         spec_tokens = pattern.findall(text)
#         for j in range(len(p_text)):
#             # all_tokens.append(1024 * torch.ones(min(len(torch.where(input['input_ids'] != 0)[0]), self.molecule_max_atoms),
#             #                    dtype=torch.int32))
#             # cur_mol += 1
#             all_tokens.append(self.llm_tokenizer(
#                 p_text[j],
#                 return_tensors='pt',
#                 add_special_tokens=False,
#                 truncation=True
#             )['input_ids'].reshape(-1))
#             # if j < len(spec_tokens):
#             #     if spec_tokens[j] == "<moleculeHere>":
#             #         all_tokens.append(-1023 * torch.ones(min(molecule.get_num_atoms(), self.molecule_max_atoms)))
#             #         cur_mol += 1
#             #     elif spec_tokens[j] == "<proteinHere>":
#             #         all_tokens.append(-1024 * torch.ones(len(protein[cur_prot].sequence)))
#             #         cur_prot += 1
#         all_tokens = torch.cat(all_tokens)
#         return {
#             "molecule": featurized_molecule,
#             "category": category,
#             # "protein": featurized_protein,
#             "text": {
#                 "input_ids": all_tokens,
#                 "attention_mask": torch.ones_like(all_tokens)
#             },
#             "valid": valid,
#             "label": label,
#             "mole_diff": mole_diff,
#             "text_diff": text_diff,
#         }

#     def get_attrs(self) -> List[str]:
#         return ["molecule", "category", "text", "valid", "label", "trans_type"]

# class MolQwenCollator(Collator):
#     def __init__(self, 
#         molecule_max_atoms: int=128,
#         llama_tokenizer: PreTrainedTokenizer=None,
#     ) -> None:
#         super().__init__()
#         self.molecule_collator = MolbertCollator()
#         # self.protein_collator = DataCollatorWithPadding(esm_tokenizer, padding=False)
#         self.text_collator = DataCollatorWithPadding(llama_tokenizer, padding="longest")

#         self.molecule_max_atoms = molecule_max_atoms

#     def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Featurized[Any]]:
#         collated = {}
#         flatted_molecule, batch_molecule = [], []
#         # for i, mol in enumerate(molecule):
#         #     for elem in mol:
#         #         flatted_molecule.append(elem)
#         #         if elem.x.shape[0] > self.molecule_max_atoms:
#         #             batch = -1 * torch.ones(elem.x.shape[0], dtype=torch.long)
#         #             perm = np.random.permutation(elem.x.shape[0])
#         #             batch[perm[:self.molecule_max_atoms]] = i
#         #         else:
#         #             batch = i * torch.ones(elem.x.shape[0], dtype=torch.long)
#         #         batch_molecule.append(batch)
#         # if len(flatted_molecule) > 0:
#         #     collated_molecule = self.molecule_collator(flatted_molecule)
#         #     collated_molecule["global_batch"] = torch.cat(batch_molecule, dim=-1)
#         #     collated["molecule"] = collated_molecule

#         # protein = [item['protein'] for item in batch]
#         text = [item['text'] for item in batch]

#         collated_molecule, collated_label, valid, match, mole_diff, text_diff = self.molecule_collator(batch)
#         collated["molecule"] = collated_molecule
#         collated["molecule_label"] = collated_label
#         collated["match"] = match
#         collated["mole_diff"] = mole_diff
#         collated["text_diff"] = text_diff
        
#         # flatted_protein, batch_protein = [], []
#         # for i, prot in enumerate(protein):
#         #     for elem in prot:
#         #         flatted_protein.append(elem)
#         #         batch_protein.append(torch.ones(elem.input_ids.shape[0], dtype=torch.long) * i)
#         # if len(flatted_protein) > 0:
#         #     collated_protein = self.protein_collator(flatted_protein)
#         #     collated_protein["global_batch"] = torch.cat(batch_protein, dim=-1)
#         #     # collated["protein"] = collated_protein
#         # else:
#         #     collated["protein"] = None

#         if not valid.all():
#             collated["text"] = {k: v[valid] for k, v in self.text_collator(text).items()}
#             collated["valid"] = valid[valid]
#         else:
#             collated["text"] = self.text_collator(text)
#             collated["valid"] = valid[valid]
#         return collated

class MolQwen(LightningModule):
    def __init__(self, config: Config):
        # super(MolQwen, self).__init__(config)
        super().__init__()

        # # load molecule structure encoder
        self.loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        self.molecule_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.config = config
        self.supported_tasks = {}
        self.featurizers = {}
        self.collators = {}
        logging.info("create model")
        self.mol_structure_encoder = SmilesMolbertModel(config)
        
        self.llm_encoder_config = AutoConfig.from_pretrained(config.llm_encoder.model_name_or_path)
        self.llm_encoder = None       # MOD: 这里将llm设置为none 暂时不加载参数 之后通过 zero-3 加载
        # self.llm_decoder = None 

        self.llm_decoder_config = AutoConfig.from_pretrained(config.llm_decoder.model_name_or_path) 
        # self.llm_decoder = AutoModel.from_config(self.llm_decoder_config)
        

        self.proj_text = nn.Linear(self.llm_encoder_config.hidden_size, self.config.fusion.hidden)

        self.fusion_layer = MolTextFusionModel(hidden_dim=self.config.fusion.hidden,
                                               num_layers=config.fusion.num_layers,
                                               num_heads=config.fusion.num_heads)  # 新增融合层      
        self.decoder_input = nn.Sequential(
                                nn.Linear(self.config.fusion.hidden, 1024),
                                nn.ReLU(),
                                nn.Linear(1024, self.llm_decoder_config.hidden_size),
                                nn.ReLU(),
                                nn.Linear(self.llm_decoder_config.hidden_size, self.llm_decoder_config.hidden_size)
                            )
        self.llm_decoder = None   
        self.lm_head = nn.Linear(self.llm_decoder_config.hidden_size, self.llm_decoder_config.vocab_size, bias=False)
        self.diff_loss = OnlyUniDiffuser(latent_dim=self.llm_encoder_config.hidden_size)

        # 可学习的损失权重（初始化为0.5和0.5，通过softmax确保权重和为1）
        self.loss_weights = nn.Parameter(torch.tensor([0.5, 0.5])) # [prior_weight, match_weight]

    def init_llm_encoder_deepspeed(self, ds_config_path: str, *, torch_dtype: Optional[torch.dtype] = None) -> None:
        if self.llm_encoder is not None:
            return
        # Local import to keep Lightning path lightweight.
        # from transformers import AutoModelForCausalLM
        from transformers.integrations.deepspeed import HfDeepSpeedConfig
        if torch_dtype is None:
            torch_dtype = torch.bfloat16
        logging.info(
            f"[MolQwen] Initializing LLM Encoder with HF DeepSpeed integration from `{self.config.llm_encoder.model_name_or_path}` "
            f"(ds_config={ds_config_path})"
        )

        # NOTE:
        # Use HuggingFace's official DeepSpeed integration to avoid meta-tensor issues with manual `deepspeed.zero.Init`.
        # Keep a reference on `self` so the integration object is not GC'd prematurely.
        self._hf_ds_config = HfDeepSpeedConfig(ds_config_path)  # type: ignore[attr-defined]
        if self.llm_encoder is None:
            # llm_encoder = AutoModelForCausalLM.from_pretrained(
            #     self.config.llm_encoder.model_name_or_path,
            #     dtype=torch_dtype,  # transformers in this env warns `torch_dtype` is deprecated; prefer `dtype`
            #     low_cpu_mem_usage=False,
            # )
            llm_encoder = AutoModel.from_pretrained(
                self.config.llm_encoder.model_name_or_path,
                config=self.llm_encoder_config,
                trust_remote_code=True  # 如果是 Qwen/ChatGLM 等国产模型需要
            )
            llm_encoder.eval()
            llm_encoder.requires_grad_(False)
            self.llm_encoder = llm_encoder
        
    def init_llm_decoder_deepspeed(self, ds_config_path: str, *, torch_dtype: Optional[torch.dtype] = None) -> None:
        
        from transformers.integrations.deepspeed import HfDeepSpeedConfig
        if torch_dtype is None:
            torch_dtype = torch.bfloat16
        logging.info(
            f"[MolQwen] Load LLM Decoder Weight with HF DeepSpeed integration from `{self.config.llm_decoder.model_name_or_path}` "
            f"(ds_config={ds_config_path})"
        )

        self._hf_ds_config = HfDeepSpeedConfig(ds_config_path) 
        if self.llm_decoder is None:
            self.llm_decoder = AutoModel.from_pretrained(
                self.config.llm_decoder.model_name_or_path,
                config=self.llm_decoder_config,
                trust_remote_code=True  # 如果是 Qwen/ChatGLM 等国产模型需要
            )
        # self.llm_decoder.load_state_dict(
        #     AutoModel.from_pretrained(self.config.llm_decoder.model_name_or_path).state_dict(),
        #     strict=True
        #     )
        
    def maybe_autocast(self, device=torch.device("cuda:0"), dtype=torch.float16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype, enabled=True)
        else:
            return contextlib.nullcontext()

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, device: Optional[str]=None) -> Self:
        if device is None:
            device = "cpu"
        config = Config(os.path.join(model_name_or_path, "config.yaml")).model
        model = cls(config, device)
        state_dict = torch.load(open(os.path.join(model_name_or_path, "pytorch_model.bin"), "rb"), map_location="cpu")
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        return model

    def add_padding(self, 
        wrapped_embeds: List[torch.Tensor], 
        wrapped_attention_mask: List[torch.Tensor], 
        targets: Optional[List[torch.Tensor]]=None, 
        padding: str="right"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(wrapped_embeds)
        max_length_batch = 0
        for i in range(batch_size):
            if wrapped_embeds[i].shape[0] > max_length_batch:
                max_length_batch = wrapped_embeds[i].shape[0]
        for i in range(batch_size):
            if wrapped_embeds[i].shape[0] < max_length_batch:
                pad_len = max_length_batch - wrapped_embeds[i].shape[0]
                padding_tokens = torch.ones((1, pad_len, wrapped_embeds[i].shape[1]), dtype=wrapped_embeds[i].dtype, device=wrapped_embeds[i].device) * self.llm_tokenizer.pad_token_id
                if padding == "right":
                    wrapped_embeds[i] = torch.cat((
                        wrapped_embeds[i], 
                        padding_tokens
                    ), dim=0)
                    wrapped_attention_mask[i] = torch.cat((
                        wrapped_attention_mask[i],
                        torch.zeros((1, pad_len), dtype=wrapped_attention_mask[i].dtype).to(wrapped_attention_mask[i].device)
                    ), dim=0)
                    if targets is not None:
                        targets[i] = torch.cat((
                            targets[i],
                            torch.ones((1, pad_len), dtype=targets[i].dtype).to(targets[i].device).fill_(-100)
                        ), dim=0)
                else:
                    wrapped_embeds[i] = torch.cat((
                        padding_tokens,
                        wrapped_embeds[i], 
                    ), dim=0)
                    wrapped_attention_mask[i] = torch.cat((
                        torch.zeros((1, pad_len), dtype=wrapped_attention_mask[i].dtype).to(wrapped_attention_mask[i].device),
                        wrapped_attention_mask[i],
                    ), dim=0)
                    if targets is not None:
                        targets[i] = torch.cat((
                            torch.ones((1, pad_len), dtype=targets[i].dtype).to(targets[i].device).fill_(-100),
                            targets[i],
                        ), dim=0)
        # if targets is not None:
        #     return torch.cat(wrapped_embeds, dim=0), torch.cat(wrapped_attention_mask, dim=0), torch.cat(targets, dim=0)
        # else:
        #     return torch.cat(wrapped_embeds, dim=0), torch.cat(wrapped_attention_mask, dim=0)
        if targets is not None:
            return torch.stack(wrapped_embeds, dim=0), torch.stack(wrapped_attention_mask, dim=0), torch.stack(targets, dim=0)
        else:
            return torch.stack(wrapped_embeds, dim=0), torch.stack(wrapped_attention_mask, dim=0)

    def get_input_embeddings(self,
        molecule: Optional[Featurized[Molecule]], 
        text: Featurized[Text],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        # device = text['input_ids'].device
        # batch_size = text['input_ids'].shape[0]
        # with self.maybe_autocast(device):
        #     with torch.no_grad():
        if molecule is not None:
            mol_hats = self.mol_structure_encoder(molecule)
            mol_feats = mol_hats['sequence_output']
            mol_lm_predict = mol_hats['masked_lm']
            # mol_feats = self.proj_mol(mol_feats)
        else:
            mol_feats = None
            mol_lm_predict = None


        # with torch.no_grad():
        #     # MOD：这里出现了device不一致的问题，加了一个鲁棒性保证
        #     if mol_feats is not None:
        #         target_device = mol_feats.device
        #     else:
        #         target_device = next(self.llm.parameters()).device

            # text_input_ids = text['input_ids'].to(target_device)
        text_input_ids = text['input_ids']

        # text_embeds = self.llm.get_input_embeddings()(text_input_ids)
        text_embeds = self.llm_encoder(
                        text_input_ids,
                        output_hidden_states=True,   # 关键
                        return_dict=True)
        # text_embeds = text_embeds.hidden_states[-1]
        text_embeds = text_embeds.last_hidden_state
        text_embeds = self.proj_text(text_embeds)
        return mol_feats, text_embeds, mol_lm_predict

    def forward(self,
        molecule_input, molecule_label, text_input, answer, prompt, mole_diff, text_diff, valid
    ) -> Dict[str, torch.Tensor]:
        with (self.maybe_autocast()):
           
            # 1. 原编码器输出（结构和损失计算不变）
            mol_embeds, text_embeds, mol_lm_predict = self.get_input_embeddings(molecule_input, text_input)
            prompt, answer = prompt['input_ids'], answer['input_ids']
            # mol_embeds, text_embeds = self.get_input_embeddings(molecule, text)
            self.diff_loss.set_seed(42)
            # if self.diff_loss.should_execute(probability=0.3):
            mol_embeds, text_embeds = self.diff_loss(mol_embeds, text_embeds, mole_diff, text_diff)

            mol_text_embedding = self.fusion_layer(mol_embeds, text_embeds)
            mol_text_embedding = self.decoder_input(mol_text_embedding)

            L, K, A, B = prompt.size(1), mol_text_embedding.size(1), answer.size(1), answer.size(0)

            # 计算损失后，删除中间特征（无需保留用于反向传播）
            del mol_embeds, text_embeds
            gc.collect()
            torch.cuda.empty_cache()
            prompt_embeds = self.llm_decoder.embed_tokens(prompt) 
            answer_embs = self.llm_decoder.get_input_embeddings()(answer)
            inputs_embeds = torch.cat([prompt_embeds, mol_text_embedding], dim=1)  
            hidden = torch.cat([inputs_embeds, answer_embs], dim=1)


            attention_mask = torch.ones(hidden.size()[:-1],
                           dtype=torch.long, device=hidden.device) 
            
            outputs = self.llm_decoder(
                inputs_embeds=hidden,
                attention_mask=attention_mask,
                return_dict=True
            )
            outputs = outputs.last_hidden_state
            logits = self.lm_head(outputs)
            # print(answer.shape)
            labels = torch.full((B, L+K+A), -100, dtype=torch.long, device=logits.device)
            labels[:, L+K:] = answer                   # 只有答案部分参与 loss 计算
            
            molecule_loss = self.molecule_loss(mol_lm_predict.view(-1, self.config.molecule.vocab_size), molecule_label['lm_label_ids'].view(-1))
            decoder_loss = self.loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
            logits = logits[:, L+K:, :]

            return {
                "molecule_loss": molecule_loss,
                "decoder_loss": decoder_loss,
                "logits": logits
            }

class MolQwenChat(MolQwen, ChatModel):
    def __init__(self, config: Config, device: str="cuda:0"):
        super().__init__(config)
        self.reset()
        self.device = device
        self.role_dict = {
            ChatModel.Role.USER: "<｜User｜>",
            ChatModel.Role.ASSISTANT: "<｜Assistant｜>",
        }

    def append_molecule(self, molecule: Molecule):
        msg = f"<molecule><representation><moleculeHere></representation><SMILES>{molecule}</SMILES></molecule> "
        molecule = self.collator.molecule_collator([self.featurizer.molecule_featurizer(molecule)]).to(self.device)
        with self.maybe_autocast(self.device):
            mol_embeds = self.mol_structure_encoder(molecule)
            mol_embeds = self.proj_mol(mol_embeds)
            self.mol_embs.append(mol_embeds.unsqueeze(0))
        if len(self.messages) > 0 and self.messages[-1][0] == ChatModel.Role.USER:
            self.messages[-1][1] += msg
        else:
            self.add_message(ChatModel.Role.USER, msg)

    def append_protein(self, protein: Protein):
        protein = self.collator.protein_collator([self.featurizer.protein_featurizer(protein)]).to(self.device)
        with self.maybe_autocast(self.device):
            prot_embeds = self.prot_structure_encoder(**protein).last_hidden_state
            prot_embeds = self.proj_prot(prot_embeds)
            self.prot_embs.append(prot_embeds)
        msg = "<protein><proteinHere></protein> "
        if len(self.messages) > 0 and self.messages[-1][0] == ChatModel.Role.USER:
            self.messages[-1][1] += msg
        else:
            self.add_message(ChatModel.Role.USER, msg)

    def compose_context(self):
        ret = ""
        for role, message in self.messages:
            if message:
                ret += self.role_dict[role] + "\n" + message + "\n"
            else:
                ret += self.role_dict[role] + "<think>\n"
        return ret

    def chat(self, user_prompt: Text) -> Text:
        if len(self.messages) > 0 and self.messages[-1][0] == ChatModel.Role.USER:
            self.messages[-1][1] += user_prompt.str
        else:
            self.add_message(ChatModel.Role.USER, user_prompt.str)
        self.add_message(ChatModel.Role.ASSISTANT, None)
        inputs = self.compose_context()

        pattern = re.compile("<moleculeHere>|<proteinHere>")
        p_text = pattern.split(inputs)
        spec_tokens = pattern.findall(inputs)
        assert len(p_text) == len(self.mol_embs) + len(self.prot_embs) + 1, "Unmatched numbers of placeholders and molecules."
        seg_tokens = [
            self.llm_tokenizer([seg], return_tensors="pt", add_special_tokens=False).to(self.device)
            for i, seg in enumerate(p_text)
        ]
        seg_embs = [self.llm.get_input_embeddings()(seg_token.input_ids) for seg_token in seg_tokens]
        input_embs = []
        cur_mol, cur_prot = 0, 0
        for i in range(len(p_text) - 1):
            input_embs.append(seg_embs[i])
            if spec_tokens[i] == "<moleculeHere>":
                input_embs.append(self.mol_embs[cur_mol])
                cur_mol += 1
            elif spec_tokens[i] == "<proteinHere>":
                input_embs.append(self.prot_embs[cur_prot])
                cur_prot += 1
        input_embs.append(seg_embs[-1])
        input_embs = torch.cat(input_embs, dim=1)

        if input_embs.shape[0] + self.config.text_generation.max_length > self.config.context_max_length:
            begin_idx = input_embs.shape[0] + self.config.text_generation.max_length - self.config.context_max_length
            input_embs = input_embs[:, begin_idx:]
            logging.warn(f"The number of tokens in current conversation exceeds the maximum context length. Only the latest {self.config.context_max_length} tokens are used.")
        output = self.llm.generate(
            inputs_embeds=input_embs,
            **self.config.text_generation.todict(),
        ).squeeze()
        output = self.llm_tokenizer.decode(output, add_special_tokens=False, skip_special_tokens=True)
        self.messages[-1][1] = output
        return output

    def reset(self):
        self.messages = []
        self.mol_embs = []
        self.prot_embs = []

# ----------------------------
# 特征融合模块（基于注意力机制）
# ----------------------------
class MatchingFusionLayer(nn.Module):
    def __init__(self, hidden_dim=5120, num_heads=16, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_mol2text = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_text2mol = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.norm4 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mol_feats, text_feats):
        """
        :param mol_feats: 分子编码器输出 [bs, mol_seq_len, hidden_dim]
        :param text_feats: 文本编码器输出 [bs, text_seq_len, hidden_dim]
        :return: 匹配得分（logits）和融合后的特征
        """
        mol_seq_len = mol_feats.shape[1]

        
        # 3. 交叉注意力（分子→文本）
        text_attn_feats, _ = self.cross_attn_mol2text(
            query=text_feats,  # 文本作为查询
            key=mol_feats,     # 分子作为键值
            value=mol_feats
        )
        text_feats = self.norm2(text_feats + self.dropout(text_attn_feats))  # 文本特征更新

        # 4. 交叉注意力（文本→分子）
        mol_attn_feats, _ = self.cross_attn_text2mol(
            query=mol_feats,   # 分子作为查询
            key=text_feats,    # 文本作为键值
            value=text_feats
        )
        mol_feats = self.norm3(mol_feats + self.dropout(mol_attn_feats))  # 分子特征更新

        # 拼接分子和文本特征
        fused_input = torch.cat([mol_feats, text_feats], dim=1)  # [bsz, total_seq_len, hidden_dim]

        # 2. 自注意力融合（全局交互）
        attn_output, _ = self.self_attn(fused_input, fused_input, fused_input)
        fused_input = self.norm1(fused_input + self.dropout(attn_output))  # 残差+归一化

        mol_feats = fused_input[:, :mol_seq_len, :]  # 分子特征使用自注意力后的结果
        text_feats = fused_input[:, mol_seq_len:, :]  # 文本特征使用自注意力后的结果


        # 前馈网络
        x = torch.cat([mol_feats, text_feats], dim=1)
        ffn_output = self.ffn(x)
        x = self.norm4(x + self.dropout(ffn_output))

        return x

class MolTextFusionModel(nn.Module):
    def __init__(self, hidden_dim=5120, num_layers=3, num_heads=16, dropout=0.1, output_dim=1):
        super().__init__()
        self.type_embedding = nn.Embedding(2, hidden_dim)  # 0:分子, 1:文本
        self.layers = nn.ModuleList([
            MatchingFusionLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        # self.mol_pooler = nn.Linear(hidden_dim, 1)  # 分子注意力池化
        # self.text_pooler = nn.Linear(hidden_dim, 1)  # 文本注意力池化
        # 匹配得分预测头（二分类：匹配/不匹配）
        # self.match_head = nn.Sequential(
        #     nn.Linear(hidden_dim * 2, hidden_dim),  # 拼接分子和文本的池化特征
        #     nn.GELU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(hidden_dim, 2)  # 输出匹配概率
        # )

    def forward(self, mol_feats, text_embeds):
        # 添加类型嵌入
        bsz = text_embeds.shape[0]
        mol_seq_len = mol_feats.shape[1]
        text_seq_len = text_embeds.shape[1]

        mol_type = torch.zeros(bsz, mol_seq_len, dtype=torch.long, device=mol_feats.device)
        text_type = torch.ones(bsz, text_seq_len, dtype=torch.long, device=text_embeds.device)
        mol_feats = mol_feats + self.type_embedding(mol_type)
        text_embeds = text_embeds + self.type_embedding(text_type)

        # 特征融合
        # x = torch.cat([mol_feats, text_embeds], dim=1)
        for layer in self.layers:
            x = layer(mol_feats, text_embeds)
            # 从 x 中拆分出更新后的分子和文本特征，用于下一层
            mol_feats = x[:, :mol_seq_len, :]
            text_embeds = x[:, mol_seq_len:, :]

        mol_text_embedding = torch.cat([text_embeds, mol_feats], dim=1)

        # 注意力池化：对每个位置计算权重，加权求和
        # print(mol_feats)
        # text_attn_weights = torch.softmax(self.text_pooler(text_embeds).squeeze(-1), dim=1)  # [bs, text_seq_len]
        # text_pooled = torch.sum(text_embeds * text_attn_weights.unsqueeze(-1), dim=1)  # [bs, hidden_dim]

        # mol_attn_weights = torch.softmax(self.mol_pooler(mol_feats).squeeze(-1), dim=1)  # [bs, mol_seq_len]
        # mol_pooled = torch.sum(mol_feats * mol_attn_weights.unsqueeze(-1), dim=1)  # [bs, hidden_dim]

     
        # print(mol_feasts)
        # mol_pooled, _ = torch.max(mol_feats, dim=1) 
        # text_pooled, _ = torch.max(text_embeds, dim=1) 
        # print(mol_pooled.shape,text_pooled.shape)

        # match_logits = self.match_head(F.normalize(torch.cat([mol_pooled, text_pooled], dim=1),p=2,dim=-1))
        
        # predclass = torch.softmax(match_logits,dim=1)[:,1]
        # predclass = match_logits[:,1]

        return mol_text_embedding
# ----------------------------
# 改进的对比损失（整合CLIP最新优化）
# ----------------------------
class CLIPStyleContrastiveLoss(nn.Module):
    def __init__(self, proj_dim=768, vocab_size=99, init_temp=0.07, temp_learnable=True):
        super().__init__()
        self.proj_dim = proj_dim
        # self.bce_loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(0.055))
        self.molecule_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.vocab_size = vocab_size

    def forward(self, match_logits,labels, mol_lm_predict, molecule_label, mol_pooled, text_pooled, hard_neg_mask):
        """
        """
        # 1. 二元交叉熵损失（分类损失）
        bce_loss = nn.CrossEntropyLoss()(
            match_logits,
            labels
        )
        # bce_loss = self.bce_loss(match_logits[:, 1], labels.float())
        
        molecule_loss = self.molecule_loss(mol_lm_predict.view(-1, self.vocab_size), molecule_label['lm_label_ids'].view(-1))
        return bce_loss, molecule_loss


# ----------------------------
# 模型主类（仅编码器+单向扩散约束）
# ----------------------------
class OnlyUniDiffuser(nn.Module):
    def __init__(self, latent_dim: int = 768):
        super().__init__()
        self.latent_dim = latent_dim

        # 固定模态引导扩散模态的注意力模块
        # self.guide = MolTextFusionModel(latent_dim)

        # 扩散先验参数（固定，不训练）
        self.num_timesteps = 1000
        self.betas = torch.linspace(0.0001, 0.02, self.num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 1. 初始化随机种子生成器（类内维护，确保每次调用使用相同种子）
        self.rng = torch.Generator(device="cuda") ##device="cuda"

    def set_seed(self, seed: int):
        """设置全局随机种子，确保所有随机操作可复现"""
        # 2. 固定Python内置随机库
        random.seed(seed)
        # 3. 固定NumPy随机库
        np.random.seed(seed)
        # 4. 固定PyTorch全局随机种子
        torch.manual_seed(seed)
        # 5. 固定当前类内的随机数生成器（关键：用于生成可复现的噪声和时间步）
        # self.rng.manual_seed(seed)

    def _get_alphas(self, t: torch.Tensor, device: torch.device) -> torch.Tensor:
        return self.alphas_cumprod.to(device)[t].unsqueeze(1).unsqueeze(1).to(torch.bfloat16)  

    def forward_diffusion(self, x0: torch.Tensor, diff_coeffi: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """仅保留前向加噪（无反向去噪，因无解码器）"""
        device = x0.device
        noise = torch.randn(size=x0.size(), device=device).to(torch.bfloat16)  
        noise = noise*diff_coeffi.view(-1, 1, 1)
        x1 = x0*(1-diff_coeffi).view(-1, 1, 1)
        x2 = x0*diff_coeffi.view(-1, 1, 1)
        alphas_cumprod_t = self._get_alphas(t, device)
        # return torch.sqrt(alphas_cumprod_t) * x0 + torch.sqrt(1 - alphas_cumprod_t) * noise
        return x1 + torch.sqrt(alphas_cumprod_t)*x2 + torch.sqrt(1-alphas_cumprod_t) * noise

    def diffusion_prior_loss(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """扩散先验约束：加噪后的特征应接近标准正态分布"""
        x_t = self.forward_diffusion(x0, t)
        # 约束x_t的分布接近N(0,I)
        return F.mse_loss(x_t, torch.randn(size=x_t.size(), generator=self.rng, device=x_t.device))  # MSE替代KL散度（更稳定）

    def should_execute(self, probability=0.3):
        rand_val = random.random()  # 也可以用 np.random.rand() 或 torch.rand()
        return rand_val < probability

    def forward(self, mol_feat: torch.Tensor, text_feat: torch.Tensor, mole_diff:torch.Tensor, text_diff:torch.Tensor) -> torch.Tensor:
        """训练逻辑：仅优化编码器，用注意力引导替代解码器"""

        # 随机采样时间步
        # t = torch.randint(0,
        #                   self.num_timesteps,
        #                   (mol_feat.shape[0],),
        #                   device=mol_feat.device,
        #                   generator=self.rng)
        t = torch.randint(0,
                          self.num_timesteps,
                          (mol_feat.shape[0],),
                          device=mol_feat.device)
        # t = torch.randint(10,
        #                   self.num_timesteps,
        #                   (100,),
        #                   device=mol_feat.device,
        #                   generator=self.rng)

        # 确定扩散模态和固定模态
       
        mol_feat = self.forward_diffusion(mol_feat, mole_diff, t)  # 分子扩散
        text_feat = self.forward_diffusion(text_feat, text_diff, t)
        return mol_feat, text_feat
        # prior_loss = self.diffusion_prior_loss(diff_feat, t)  # 扩散先验约束
        # cond_feat = text_feat  # 文本固定

        # match_logits_diff, diff_guided, cond_guided = self.guide(diff_feat, cond_feat)
        

        #     return match_logits_diff, diff_guided, cond_guided  # 匹配损失权重更高
        # else:
        #     diff_feat = self.forward_diffusion(text_feat, t)  # 文本扩散
        #     prior_loss = self.diffusion_prior_loss(diff_feat, t)  # 扩散先验约束
        #     cond_feat = mol_feat  # 分子固定

        #     match_logits_diff, cond_guided, diff_guided = self.guide(cond_feat, diff_feat)

        #     return match_logits_diff, cond_guided, diff_guided  # 匹配损失权重更高
