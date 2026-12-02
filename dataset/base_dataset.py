import random
from abc import ABC, abstractmethod
from functools import wraps
from typing import List, Optional, Tuple, Union

import torch
from typing_extensions import Self, Any

import copy
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.config import Config
from utils.featurizer.featurizer import Featurizer, Featurized
from utils.lm_utils import InputExample, convert_example_to_features, unmask_lm_labels, get_seq_lengths


def assign_split(func):
    @wraps(func)
    def wrapper(self, **kwargs):
        train, valid, test = func(self, **kwargs)
        if train is not None:
            train.split = "train"
        if valid is not None:
            valid.split = "valid"
        test.split = "test"
        return train, valid, test
    return wrapper

def featurize(func):
    @wraps(func)
    def wrapper(self, index: int) -> Featurized[Any]:
        # Perform featurization after the __getitem__() function of a dataset
        kwargs = func(self, index)
        # We skip featurizing labels for validation and test sets
        # if not getattr(self, "split") == "train":
        #     kwargs.pop("label")
        return self.featurizer(**kwargs)
    return wrapper

class BaseDataset(Dataset, ABC):
    def __init__(self, cfg: Config, featurizer: Featurizer, train_type='train_fold_4',inference_mode=False) -> None:
        super(BaseDataset, self).__init__()
        self.cfg = cfg
        self.featurizer = featurizer
        self.sample_counter = 0
        self.permute = self.cfg.permute
        self.single_seq_len, self.total_seq_len = get_seq_lengths(self.cfg.max_seq_length, self.cfg.is_same_smiles)
        self.is_same = self.cfg.is_same_smiles
        self.inference_mode = inference_mode
        self._load_data()


    def get_subset(self, indexes: List[int], attrs: List[str]) -> Self:
        new_dataset = copy.deepcopy(self)
        for attr in attrs:
            values = getattr(new_dataset, attr)
            new_dataset.__setattr__(attr, [values[i] for i in indexes])
        return new_dataset

    @abstractmethod
    def _load_data(self) -> None:
        raise NotImplementedError

    # @abstractmethod
    # @assign_split
    # def split(self, split_cfg: Optional[Config]=None) -> Tuple[Any, Any, Any]:
    #     raise NotImplementedError

    @abstractmethod
    def get_sequence(self, index, *args, **kwargs) -> Tuple[Optional[List[str]], bool]:
        raise NotImplementedError

    @abstractmethod
    def get_related_seq(self, index: int, max_retries: int = 10) -> Tuple[Optional[List[str]], bool]:
        raise NotImplementedError

    @abstractmethod
    def get_unrelated_seq(self, avoid_idx, max_retries: int = 10) -> Tuple[Optional[List[str]], bool]:
        raise NotImplementedError

    def save(self, file: str, format: str='lmdb') -> None:
        raise NotImplementedError

    def get_sample(self, index: int) -> Tuple[Optional[List[str]], Optional[List[str]], bool, bool]:
        """
        Get one sample from the data consisting of one or two sequences.

        If `is_same` task is selected two sequences are returned:
            - with prob. 50% these are two related sequences.
            - with 50% the second sequence will be a random one.
        Args:
            index: The index of the input sequence

        Returns:
            seq1: first sequences
            seq2: second sequence
            label: relative to the `is_same` task
            valid: overall validity of this sample
        """
        is_same_label = False

        # retrieve the first sequence
        seq1, valid1 = self.get_sequence(index)

        # if the requested sequence is invalid -> bail
        if not valid1 or (seq1 and len(seq1) > self.single_seq_len):
            return seq1[:self.single_seq_len], None, is_same_label, True

        # just `maskedLM`, no `is_same`
        if not self.is_same:
            return seq1, None, is_same_label, True

        # get second sample
        if random.random() > 0.5:
            # get a related sequence
            seq2, valid2 = self.get_related_seq(index)
            is_same_label = True
        else:
            # get a un-related second sequence
            seq2, valid2 = self.get_unrelated_seq(avoid_idx=index)

        # if the requested mol is invalid OR too long -> bail
        if not valid2 or (seq2 and len(seq2) > self.single_seq_len):
            return None, None, is_same_label, False

        return seq1, seq2, is_same_label, True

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

    def prepare_sample(
            self,
            cur_id: int,
            t1: Optional[Union[List[str], str]],
            t2: Optional[Union[List[str], str]] = None,
            is_same: Optional[bool] = None,
    ):

        # combine to one sample
        # print(t1)
        cur_example = InputExample(guid=cur_id, tokens_a=t1, tokens_b=t2, is_next=is_same)

        # transform sample to original_features
        cur_features = convert_example_to_features(
            cur_example, self.total_seq_len, self.featurizer.molecule_featurizer, self.inference_mode
        )

        # get the unmasked label id's - useful for calculating accuracy
        # unmasked_lm_label_ids = unmask_lm_labels(cur_features.input_ids, cur_features.lm_label_ids)

        # create final tensor
        inputs = dict(
            input_ids=torch.tensor(cur_features.input_ids, dtype=torch.long),
            # token_type_ids=torch.tensor(cur_features.segment_ids, dtype=torch.long),
            attention_mask=torch.tensor(cur_features.input_mask, dtype=torch.long),
        )

        labels = dict(
            lm_label_ids=torch.tensor(cur_features.lm_label_ids, dtype=torch.long),
            # unmasked_lm_label_ids=torch.tensor(unmasked_lm_label_ids, dtype=torch.long),
        )

        if self.is_same:
            labels['is_same'] = torch.tensor(cur_features.is_next, dtype=torch.long)

        return inputs, labels

    @classmethod
    def from_file(cls, file: str, format: str='lmdb') -> Self:
        raise NotImplementedError

    @featurize
    def __getitem__(self, index) -> Any:
        raise NotImplementedError