import logging
from typing import List
from typing import Dict, Tuple

from models.molecule.base import FlexibleBertModel
from tasks.tasks import MaskedLMTask, IsSameTask, PhyschemTask, BaseTask
from utils.lm_utils import get_seq_lengths, BertConfigExtras
from utils.featurizer.molfeaturizer import PhysChemFeaturizer, SmilesIndexFeaturizer
import pytorch_lightning as pl
import torch
from torch import nn


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class SmilesMolbertModel(pl.LightningModule):

    def __init__(self, config):
        super().__init__()
        # self.save_hyperparameters(args)

        self.config = self.get_config(config)
        self.tasks = self.get_tasks(self.config)
        # if len(self.tasks) == 0:
        #     raise ValueError('You did not specify any tasks... exiting.')
        self.model = FlexibleBertModel(self.config, self.tasks)

    def forward(self, molecule: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.model(**molecule)
    
    def get_config(self,config):
        # if not hasattr(self.hparams, 'vocab_size') or not self.hparams.vocab_size:
        #     self.hparams.vocab_size = 63
        # print(config['model'])
        if config.molecule.tiny:
            config = BertConfigExtras(
                vocab_size_or_config_json_file=config.molecule.vocab_size,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=config.molecule.max_position_embeddings,
                num_physchem_properties=config.molecule.num_physchem_properties,
                named_descriptor_set=config.molecule.named_descriptor_set,
                is_same_smiles=config.molecule.is_same_smiles,
                masked_lm=config.molecule.masked_lm,
            )
        else:
            config = BertConfigExtras(
                vocab_size_or_config_json_file=config.molecule.vocab_size,
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                max_position_embeddings=config.molecule.max_position_embeddings,
                num_physchem_properties=config.molecule.num_physchem_properties,
                named_descriptor_set=config.molecule.named_descriptor_set,
                is_same_smiles=config.molecule.is_same_smiles,
                masked_lm=config.molecule.masked_lm,
            )
        return config

    def get_tasks(self, config):
        """ Task list should be converted to nn.ModuleList before, not done here to hide params from torch """
        # tasks: List[BaseTask] = []
        if config.masked_lm:
            tasks=MaskedLMTask(name='masked_lm', config=config)
        return tasks

    def check_physchem_output_size(self, config):
        num_physchems_for_subset = PhysChemFeaturizer(named_descriptor_set=config.named_descriptor_set).output_size
        return config
