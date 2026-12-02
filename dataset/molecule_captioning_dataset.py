import random
from typing import Tuple, Union, Any, Dict, Optional, List

import numpy as np
import torch
from typing_extensions import Self

import json
import os
from torch.utils.data import Dataset

from data import Molecule, Text
from dataset.base_dataset import BaseDataset, assign_split, featurize
from utils.config import Config
from utils.featurizer.featurizer import Featurizer, Featurized
import csv

from utils.featurizer.molfeaturizer import PhysChemFeaturizer
from utils.featurizer.molbert_featurizer import MolBertFeaturizer
# from utils.mol_featurizer import MolGraphFeaturizer
import re
from utils.featurizer.molfeaturizer import SmilesIndexFeaturizer
from utils.lm_utils import get_seq_lengths
from utils.collator import Collator, MolbertCollator
from utils.config import Config
from utils.featurizer.featurizer import Featurizer, Featurized, ProteinTransformersFeaturizer
from transformers import PreTrainedTokenizer, DataCollatorWithPadding, AutoTokenizer

class MoleculeCaptioningDataset(BaseDataset):
    def __init__(self, cfg: Config, featurizer: Featurizer) -> None:
        self.molecules, self.labels, self.matches = [], [], []
        self.num_physchem = cfg.num_physchem_properties

        if self.num_physchem > 0:
            descriptor_list = PhysChemFeaturizer.get_descriptor_subset('all', self.num_physchem)
            self.physchem_featurizer = PhysChemFeaturizer(descriptors=descriptor_list, normalise=True)

        super(MoleculeCaptioningDataset, self).__init__(cfg, featurizer)

    def __len__(self) -> int:
        return len(self.molecules)

    @featurize
    def __getitem__(self, index) -> Dict[str, Featurized[Any]]:
        cur_id = index
        self.sample_counter += 1
        t1, t2, is_same, valid = self.get_sample(index)

        if not valid:
            inputs, categories = self.get_invalid_sample()
            return {
                "molecule": self.molecules[index],
                "input": inputs,
                "category": categories,
                "text": self.labels[index],
                "valid": False,
                "label": self.matches[index]
            }  # not valid

        inputs, categories = self.prepare_sample(cur_id, t1, t2, is_same)
        return {
            "molecule": self.molecules[index],
            "input": inputs,
            "category": categories,
            "text": self.labels[index],
            "valid": True,
            "label": self.matches[index]
        }  # valid

        # return {
        #     "molecule": self.molecules[index],
        #     "label": self.labels[index],
        # }

class MoleculeCaptioningEvalDataset(MoleculeCaptioningDataset):
    def __init__(self) -> None:
        super(MoleculeCaptioningEvalDataset, self).__init__()
        self.molecules, self.labels = [], []

    @classmethod
    def from_train_set(cls, dataset: MoleculeCaptioningDataset) -> Self:
        mol2label = dict()
        for i in range(len(dataset)):
            molecule = dataset.molecule[i]
            label = dataset.label[i]
            input = dataset.input[i]
            category = dataset.category[i]
            text = dataset.text[i]
            valid = dataset.valid[i]
            dict_key = str(molecule)
            if dict_key not in mol2label:
                mol2label[dict_key] = []
            mol2label[dict_key].append((molecule, label))
        new_dataset = cls()
        for k, v in mol2label.items():
            new_dataset.molecules.append(v[0][0])
            new_dataset.labels.append(v[0][1])
        new_dataset.featurizer = dataset.featurizer
        return new_dataset

    def __len__(self) -> int:
        return len(self.molecules)

    # @featurize
    # def __getitem__(self, index) -> Dict[str, Featurized[Any]]:
    #     return {
    #         "molecule": self.molecules[index],
    #         "label": self.labels[index],
    #     }

    def get_labels(self) -> List[List[Molecule]]:
        return self.labels

class CheBI20ForMol2Text(BaseDataset):
    def __init__(self, cfg: Config, featurizer: Featurizer, train_type='train', inference_mode=False) -> None:
        self.molecules, self.text, self.prompts, self.answers, self.trans_type = [], [], [], [], []
        self.mole_diff, self.text_diff = [],[]
        self.num_physchem = cfg.num_physchem_properties
        self.train_type = train_type
        # self.inference_mode = inference_mode

        if self.num_physchem > 0:
            descriptor_list = PhysChemFeaturizer.get_descriptor_subset('all', self.num_physchem)
            self.physchem_featurizer = PhysChemFeaturizer(descriptors=descriptor_list, normalise=True)

        super(CheBI20ForMol2Text, self).__init__(cfg, featurizer)


    def calculate_physchem_props(self, smiles: str):
        physchem, valid = self.physchem_featurizer.transform_single(smiles)
        assert bool(valid), f'Cannot compute the physchem props for {smiles}'

        # if bool(valid):
        #     return physchem[: self.num_physchem]
        # else:
        #     return None

        return physchem[: self.num_physchem]
    
    def __len__(self) -> int:
        return len(self.molecules)


    def get_sequence(
        self, index: int, permute_sample: bool = False, *args, **kwargs
    ) -> Tuple[Optional[List[str]], bool]:
        """
        Returns a permuted SMILES given a position index
        """

        sequence = self.molecules[index].smiles
        if sequence is None:
            return None, False

        # if self.permute or permute_sample:
        #     permutation = self.featurizer.molecule_featurizer.permute_smiles(smiles_str=sequence)
        # else:
        #     permutation = self.featurizer.molecule_featurizer.standardise(sequence)

        # if permutation is None or not self.featurizer.molecule_featurizer.is_legal(permutation):
        #     return None, False

        return sequence, True

    def get_related_seq(self, index: int, max_retries: int = 10) -> Tuple[Optional[List[str]], bool]:
        """
        Returns a permuted SMILES given a position index
        """
        # related seq is always permuted
        seq, valid = self.get_sequence(index, permute_sample=True)

        return seq, valid

    def get_unrelated_seq(self, avoid_idx: int, max_retries: int = 10) -> Tuple[Optional[List[str]], bool]:
        """
        Tries to returns a permuted SMILES different than the one in input
        """
        for _ in range(max_retries):

            index = random.randint(0, len(self) - 1)

            if index == avoid_idx:
                continue

            seq, valid = self.get_sequence(index, permute_sample=True)

            if valid:
                return seq, True

        return None, False

    def get_invalid_sample(self):

        inputs, labels = super().get_invalid_sample()

        if self.num_physchem > 0:
            labels['physchem_props'] = torch.zeros(self.num_physchem, dtype=torch.float)

        return inputs, labels

    def prepare_sample(
        self,
        cur_id: int,
        t1: Optional[Union[List[str], str]],
        t2: Optional[Union[List[str], str]] = None,
        is_same: Optional[bool] = None,
    ):

        assert t1 is not None

        encoded_tokens_a = list(self.featurizer.molecule_featurizer.encode(t1))
        encoded_tokens_b = list(self.featurizer.molecule_featurizer.encode(t2)) if t2 else None

        inputs, labels = super().prepare_sample(cur_id, encoded_tokens_a, encoded_tokens_b, is_same)

        # if self.num_physchem > 0:
        #     # get the original sequence of the sample to support cache indexing
        #     sequence = str(self.molecules[cur_id].smiles)
        #     physchem_properties = self.calculate_physchem_props(sequence)

        #     # if physchem_properties is None:
        #     #     return None, None

        #     labels['physchem_props'] = torch.tensor(physchem_properties, dtype=torch.float)

        return inputs, labels

    def _load_data(self) -> None:
        # self.split_indexes = {}
        # cnt = 0
        # for split in ["train_10w", "validation_10w", "test_10w"]:
        #     self.split_indexes[split] = []
        # print(self.trans_type)
        with open(os.path.join(self.cfg.path, f"{self.train_type}.csv"), "r") as f:
            # reader = csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
            reader = csv.reader(f)
            cur = 0
            header = next(reader)  
            for line in reader:
                # Getting the length of a list could be slow
                # self.split_indexes[split].append(cnt)
                # cnt += 1
                cur += 1
                self.molecules.append(Molecule.from_smiles(line[0]))
                # self.labels.append(Text.from_str(line["SMILES"]))
                # self.labels.append(Text.from_str("SMILES:" + line["SMILES"] +
                #                                  "; " + line["Description"]))
                
                self.text.append(Text.from_str(line[1]))
                self.prompts.append(Text.from_str(line[1]))
                # self.matches.append(1)
                # self.trans_type.append(int(line["Trans_type"]))
                ty = int(line[2])
                ### ty: 0:根据分子生成功能文本  1:根据功能文本生成分子  2:根据提示词优化分子结构
                self.trans_type.append(ty)
                if ty == 0:            ## 生成文本
                    self.answers.append(Text.from_str(line[4]))
                else:                 ## 生成分子
                    self.answers.append(Text.from_str(line[3]))

                if ty == 0:          
                    self.text_diff.append(1)
                else:
                    self.text_diff.append(0)
                if ty == 1:         
                    self.mole_diff.append(1)
                else:
                    self.mole_diff.append(0)

                if cur >= 5 and self.cfg.debug:
                    break
        """
        复制原数据集生成负样本，不改变原始数据
        """
        N = len(self.molecules)
        if N != len(self.text):
            raise ValueError("原始分子和文本数量必须相等")
    
    @featurize
    def __getitem__(self, index) -> Dict[str, Featurized[Any]]:
        cur_id = index
        self.sample_counter += 1
        t1, t2, is_same, valid = self.get_sample(index)

        if not valid:
            # print("have not valid")
            inputs, categories = self.get_invalid_sample()
            return {
                # "molecule": self.molecules[index],
                "molecule_input": inputs,
                "molecule_label": categories,
                "text_input": self.text[index], 
                "answer": self.answers[index],
                "prompt":  self.prompts[index],
                "mole_diff": self.mole_diff[index],
                "text_diff": self.text_diff[index],
                "valid": False,
            }  # not valid
        # print(self.labels[index])
        inputs, categories = self.prepare_sample(cur_id, t1, t2, is_same)
        return {
            # "molecule": self.molecules[index],
            "molecule_input": inputs,                 ### 分子输入
            "molecule_label": categories,          ### 分子标签
            "text_input": self.text[index],      ### 文本
            "answer": self.answers[index], 
            "prompt":  self.prompts[index],   
            "mole_diff": self.mole_diff[index],
            "text_diff": self.text_diff[index],
            "valid": True,
        }  # valid  

class MolQwenFeaturizer(Featurizer):
    def __init__(self,
        molecule_max_atoms: int=150,
        llm_encoder_tokenizer: str=None,
        llm_decoder_tokenizer: str=None,
        text_max_length: int=512,
        is_same_smiles: bool=False
    ) -> None:
        super().__init__()
        single_seq_len, total_seq_len = get_seq_lengths(molecule_max_atoms, is_same_smiles)
        self.molecule_featurizer = SmilesIndexFeaturizer.bert_smiles_index_featurizer(total_seq_len)

        # esm_tokenizer = EsmTokenizer.from_pretrained(esm_tokenizer)
        # self.protein_featurizer = ProteinTransformersFeaturizer(esm_tokenizer, protein_max_length)
        self.llm_encoder_tokenizer = AutoTokenizer.from_pretrained(llm_encoder_tokenizer, model_max_length=text_max_length, truncation=True, truncation_side="left")
        self.llm_decoder_tokenizer = AutoTokenizer.from_pretrained(llm_decoder_tokenizer, model_max_length=text_max_length, truncation=True, truncation_side="left")

        self.molecule_max_atoms = molecule_max_atoms
    
    def __call__(self, molecule_input: Dict[str, torch.Tensor]=dict(),
                molecule_label: Dict[str, torch.Tensor]=dict(),
                #  molecule: List[Molecule]=[],
                #  protein: List[Protein]=[],
                text_input: Text=None,
                answer: Text=None,
                prompt: Text=None,
                mole_diff: int=0,
                text_diff: int=0,
                valid: bool=True,) -> Dict[str, Any]:
        text_input, answer, prompt = text_input.str, answer.str, prompt.str
        featurized_molecule = molecule_input      
       
        text_input_tokens = self.llm_encoder_tokenizer(
            text_input,
            return_tensors='pt',
            add_special_tokens=False,
            truncation=True
        )['input_ids'].reshape(-1)

        answer_tokens = self.llm_decoder_tokenizer(
            answer,
            return_tensors='pt',
            add_special_tokens=False,
            truncation=True
        )['input_ids'].reshape(-1)

        prompt_tokens = self.llm_decoder_tokenizer(
            prompt,
            return_tensors='pt',
            add_special_tokens=False,
            truncation=True
        )['input_ids'].reshape(-1)
            # if j < len(spec_tokens):
            #     if spec_tokens[j] == "<moleculeHere>":
            #         all_tokens.append(-1023 * torch.ones(min(molecule.get_num_atoms(), self.molecule_max_atoms)))
            #         cur_mol += 1
            #     elif spec_tokens[j] == "<proteinHere>":
            #         all_tokens.append(-1024 * torch.ones(len(protein[cur_prot].sequence)))
            #         cur_prot += 1
        return {
            "molecule_input": featurized_molecule,
            "molecule_label": molecule_label,
            # "protein": featurized_protein,
            "text_input": {
                "input_ids": text_input_tokens,
                "attention_mask": torch.ones_like(text_input_tokens)
            },
            "answer": {"input_ids": answer_tokens},
            "prompt": {"input_ids":prompt_tokens},
            "mole_diff": mole_diff,
            "text_diff": text_diff,
            "valid": valid
        }

    def get_attrs(self) -> List[str]:
        return ["molecule_input", "molecule_label", "text_input", "answer", "prompt", "mole_diff", "text_diff", "valid"]


class MolQwenCollator(Collator):
    def __init__(self, 
        molecule_max_atoms: int=150,
        llm_encoder_tokenizer_path: str='',
        llm_decoder_tokenizer_path: str='',
        text_max_length: int=512
    ) -> None:
        super().__init__()
        self.molecule_collator = MolbertCollator()
        self.llm_encoder_tokenizer, self.llm_decoder_tokenizer = AutoTokenizer.from_pretrained(llm_encoder_tokenizer_path, model_max_length=text_max_length, truncation=True, truncation_side="left"), AutoTokenizer.from_pretrained(llm_decoder_tokenizer_path, model_max_length=text_max_length, truncation=True, truncation_side="left")
        self.text_encoder_collator, self.text_decoder_collator = DataCollatorWithPadding(self.llm_encoder_tokenizer, padding="longest"), DataCollatorWithPadding(self.llm_decoder_tokenizer, padding="longest")

        self.molecule_max_atoms = molecule_max_atoms

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Featurized[Any]]:
        collated = {}
        # flatted_molecule, batch_molecule = [], []
        text_input = [item['text_input'] for item in batch]
        answer = [item['answer'] for item in batch]
        prompt = [item['prompt'] for item in batch]

        collated_molecule, collated_label, valid, mole_diff, text_diff = self.molecule_collator(batch)
        collated["molecule_input"] = collated_molecule
        collated["molecule_label"] = collated_label
        collated["mole_diff"] = mole_diff
        collated["text_diff"] = text_diff

        if not valid.all():
            collated["text_input"] = {k: v[valid] for k, v in self.text_encoder_collator(text_input).items()}
            collated["answer"] = {k: v[valid] for k, v in self.text_decoder_collator(answer).items()}
            collated["prompt"] = {k: v[valid] for k, v in self.text_decoder_collator(prompt).items()}
            collated["valid"] = valid[valid]
        else:
            collated["text_input"] = {k: v[valid] for k, v in self.text_encoder_collator(text_input).items()}
            collated["answer"] = {k: v[valid] for k, v in self.text_decoder_collator(answer).items()}
            collated["prompt"] = {k: v[valid] for k, v in self.text_decoder_collator(prompt).items()}
            collated["valid"] = valid[valid]
        return collated