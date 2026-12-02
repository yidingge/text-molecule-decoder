from abc import ABC, abstractmethod
from typing import Any, Dict, List

# from torch_geometric.data import Data, Batch
import torch

from transformers import AutoTokenizer, DataCollatorWithPadding

class Collator(ABC):
    def __init__(self) -> None:
        pass

    @abstractmethod
    def __call__(self, inputs: List[Any]) -> Any:
        raise NotImplementedError

    def _collate_single(self, data):
        # if isinstance(data[0], Data):
        #     return Batch.from_data_list(data)
        if torch.is_tensor(data[0]):
            return torch.stack([x.squeeze() for x in data])
        elif isinstance(data[0], int):
            return torch.tensor(data).view((-1, 1))

# class PygCollator(Collator):
#     def __init__(self, follow_batch: List[str]=[], exclude_keys: List[str]=[]) -> None:
#         super().__init__()
#         self.follow_batch = follow_batch
#         self.exclude_keys = exclude_keys

#     def __call__(self, inputs: List[Data]) -> Batch:
#         return Batch.from_data_list(inputs, follow_batch=self.follow_batch, exclude_keys=self.exclude_keys)

class ListCollator(Collator):
    def __call__(self, inputs: List[Any]) -> Any:
        return inputs

class ClassLabelCollator(Collator):
    def __call__(self, inputs: List[Any]) -> Any:
        batch = torch.stack(inputs)
        return batch


class DPCollator(Collator):
    def __init__(self):
        super(DPCollator, self).__init__()

    def __call__(self, mols):
        batch = self._collate_single(mols)
        return batch


class EnsembleCollator(Collator):
    def __init__(self, to_ensemble: Dict[str, Collator]) -> None:
        super().__init__()
        self.collators = {}
        for k, v in to_ensemble.items():
            self.collators[k] = v

    def __call__(self, inputs: List[Dict[str, Any]]) -> Dict[Any, Any]:
        collated = {}
        for k in inputs[0]:
            collated[k] = self.collators[k]([item[k] for item in inputs])
        return collated

    def get_attrs(self) -> List[str]:
        return list(self.collators.keys())

class MolbertCollator(Collator):
    """
    A custom data loader that does some molbert specific things.
    1) it skips invalid batches and replaces them with oversampled valid batches such that always n_batches are
       created.
    2) it does the valid filtering and trimming in the workers
    """

    def __init__(self):
        super(MolbertCollator, self).__init__()
        # See dataloader.pyi for examplanation of type: ignore

    @staticmethod
    def trim_batch(batch_inputs, batch_labels):
        _, cols = torch.where(batch_inputs['attention_mask'] == 1)
        max_idx: int = int(cols.max().item() + 1)

        # for k in ['input_ids', 'token_type_ids', 'attention_mask']:
        for k in ['input_ids', 'attention_mask']:
            batch_inputs[k] = batch_inputs[k][:, :max_idx].contiguous()

        # for k in ['lm_label_ids', 'unmasked_lm_label_ids']:
        for k in ['lm_label_ids']:
            batch_labels[k] = batch_labels[k][:, :max_idx].contiguous()

        return batch_inputs, batch_labels

    def __call__(self, batch):
        # 1. 提取 inputs (molecule特征)
        inputs = [item['molecule_input'] for item in batch]
        labels = [item['molecule_label'] for item in batch]
        valids = torch.tensor([item['valid'] for item in batch])
        mole_diff = torch.tensor([item['mole_diff'] for item in batch])
        text_diff = torch.tensor([item['text_diff'] for item in batch])

        # 将列表转换为批次张量
        batch_inputs = {
            "input_ids": torch.stack([x["input_ids"] for x in inputs]),
            # "token_type_ids": torch.stack([x["token_type_ids"] for x in inputs]),
            "attention_mask": torch.stack([x["attention_mask"] for x in inputs])
        }
        
        batch_labels = {
            "lm_label_ids": torch.stack([x["lm_label_ids"] for x in labels])
        }


        batch_valids = valids
        if not valids.all():
            # filter invalid
            batch_inputs = {k: v[valids] for k, v in batch_inputs.items()}
            batch_labels = {k: v[valids] for k, v in batch_labels.items()}
            matches = matches[valids]
            mole_diff = mole_diff[valids]
            text_diff = text_diff[valids]
            # keep trues only to make sure the format is the same
            batch_valids = valids[valids]

        # whole batch is invalid?
        if len(batch_valids) == 0:
            return None, None, valids, matches, mole_diff, text_diff

        # trim out excessive padding
        batch_inputs, batch_labels = self.trim_batch(batch_inputs, batch_labels)
        return batch_inputs, batch_labels, valids, mole_diff, text_diff


    def __iter__(self):
        num_batches_so_far = 0
        num_total_batches = len(self)
        num_accessed_batches = 0

        while num_batches_so_far < num_total_batches:
            for (batch_inputs, batch_labels), valids in super().__iter__():
                num_accessed_batches += 1
                if len(valids) == 0:
                    logging.info('EMPTY BATCH ENCOUNTERED. Skipping...')
                    continue
                num_batches_so_far += 1
                yield (batch_inputs, batch_labels), valids

        logging.info(
            f'Epoch finished. Accessed {num_accessed_batches} batches in order to train on '
            f'{num_total_batches} batches.'
        )
