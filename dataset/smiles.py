import logging
import random
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Union
import json

import torch
from utils.lm_utils import InputExample, convert_example_to_features, unmask_lm_labels
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class BaseDataset(Dataset, ABC):
    def __init__(
        self, input_path, featurizer, total_seq_len, inference_mode: bool = False
    ):
        self.sequence_file = input_path
        self.featurizer = featurizer


        self.sequences = self.load_sequences(self.sequence_file)
        self.sample_counter = 0
        self.inference_mode = inference_mode
        self.total_seq_len = total_seq_len

    @staticmethod
    def load_sequences(sequence_file):
       return json.load(open(sequence_file))

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        cur_id = index
        self.sample_counter += 1
        smiles_seq, smiles_valid = self.get_sample(index)
        # print(smiles_seq)
        if not smiles_valid:
            return self.get_invalid_sample(), False  # not valid

        return self.prepare_sample(cur_id, smiles_seq), True  # valid

    def get_invalid_sample(self):
        inputs = dict(
            input_ids=torch.zeros(self.total_seq_len, dtype=torch.long),
            token_type_ids=torch.zeros(self.total_seq_len, dtype=torch.long),
            attention_mask=torch.zeros(self.total_seq_len, dtype=torch.long),
        )

        labels = dict(
            lm_label_ids=torch.tensor([-1] * self.total_seq_len, dtype=torch.long),
            unmasked_lm_label_ids=torch.tensor([-1] * self.total_seq_len, dtype=torch.long),
        )

        if self.is_same:
            labels['is_same'] = torch.tensor(0, dtype=torch.long)

        return inputs, labels

    def get_sample(self, index: int) -> Tuple[Optional[List[str]], Optional[List[str]], bool, bool]:

        seq_smiles, valid = self.get_sequence(index)

        if not valid or (seq_smiles and len(seq_smiles) > self.total_seq_len):
            return None, False
        
        return seq_smiles, True

    def prepare_sample(
        self,
        cur_id: int,
        t1: Optional[Union[List[str], str]],
    ):

        encoded_tokens_a = list(self.featurizer.encode(t1))
        # combine to one sample
        cur_example = InputExample(guid=cur_id, tokens_a=encoded_tokens_a)

        # transform sample to original_features
        cur_features = convert_example_to_features(
            cur_example, self.total_seq_len, self.featurizer, self.inference_mode
        )

        # get the unmasked label id's - useful for calculating accuracy
        unmasked_lm_label_ids = unmask_lm_labels(cur_features.input_ids, cur_features.lm_label_ids)

        # create final tensor
        inputs = dict(
            input_ids=torch.tensor(cur_features.input_ids, dtype=torch.long),
            token_type_ids=torch.tensor(cur_features.segment_ids, dtype=torch.long),
            attention_mask=torch.tensor(cur_features.input_mask, dtype=torch.long),
        )

        labels = dict(
            lm_label_ids=torch.tensor(cur_features.lm_label_ids, dtype=torch.long),
            unmasked_lm_label_ids=torch.tensor(unmasked_lm_label_ids, dtype=torch.long),
        )
        
        return inputs, labels

    def get_sequence(
        self, index: int, *args, **kwargs
    ) -> Tuple[Optional[List[str]], bool]:
        """
        Returns a permuted SMILES given a position index
        """

        sequence = self.sequences[index][0]
        if sequence is None:
            return None, False

      
        permutation = self.featurizer.standardise(sequence)


        if permutation is None or not self.featurizer.is_legal(permutation):
            return None, False

        return permutation, True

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