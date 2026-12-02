import logging
from abc import abstractmethod
from argparse import Namespace
from typing import Dict, Tuple

import pytorch_lightning as pl
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts, StepLR
from transformers import (
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_constant_schedule_with_warmup,
    get_cosine_with_hard_restarts_schedule_with_warmup,
    BertPreTrainedModel,
    BertModel,
)
from torch.optim import AdamW
from transformers.models.bert.modeling_bert import BertEncoder, BertPooler
from transformers.models.deprecated.transfo_xl.modeling_transfo_xl import PositionalEmbedding


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

MolbertBatchType = Tuple[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], torch.Tensor]


class SuperPositionalEmbedding(PositionalEmbedding):
    """
    Same as PositionalEmbedding in XLTransformer, BUT
    has a different handling of the batch dimension that avoids cumbersome dimension shuffling
    """

    def forward(self, pos_seq, bsz=None):
        # MOD: 这里不会自动的将inv_ferq移动到cuda上，所以手动移动了一下
        inv_freq = self.inv_freq.to(pos_seq.device)
        sinusoid_inp = torch.ger(pos_seq, inv_freq)
        pos_emb = torch.cat([sinusoid_inp.sin(), sinusoid_inp.cos()], dim=-1)
        pos_emb = pos_emb.unsqueeze(0)
        if bsz is not None:
            pos_emb = pos_emb.expand(bsz, -1, -1)
        return pos_emb


class SuperPositionalBertEmbeddings(nn.Module):
    """
    Same as BertEmbeddings, BUT
    uses non-learnt (computed) positional embeddings
    """

    def __init__(self, config):
        super(SuperPositionalBertEmbeddings, self).__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=0)
        self.position_embeddings = SuperPositionalEmbedding(config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        # self.LayerNorm is not snake-cased to stick with TensorFlow model variable name and be able to load
        # any TensorFlow checkpoint file
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, token_type_ids=None, position_ids=None, inputs_embeds=None, past_key_values_length=None):
        # do word embedding first to determine its type (float or half)
        # print()
        words_embeddings = self.word_embeddings(input_ids)

        # if position_ids or token_type_ids were not provided, used defaults
        if position_ids is None:
            seq_length = input_ids.size(1)
            position_ids = torch.arange(seq_length, dtype=words_embeddings.dtype, device=words_embeddings.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        if inputs_embeds is None:
            inputs_embeds = words_embeddings
        position_embeddings = self.position_embeddings(position_ids, input_ids.size(0))
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        # print(inputs_embeds.shape, position_embeddings.shape, token_type_embeddings.shape)
        embeddings = inputs_embeds + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class SuperPositionalBertModel(BertModel):
    """
    Same as BertModel, BUT
    uses SuperPositionalBertEmbeddings instead of BertEmbeddings
    """

    def __init__(self, config):
        super(BertModel, self).__init__(config)

        self.embeddings = SuperPositionalBertEmbeddings(config)
        self.encoder = BertEncoder(config)
        self.pooler = BertPooler(config)
        self.init_weights()

        self.attn_implementation = "sdpa"
        self.position_embedding_type = "relative"


class FlexibleBertModel(BertPreTrainedModel):
    """
    General BERT model with tasks to specify
    """

    def __init__(self, config, tasks):
        super().__init__(config, tasks)
        self.bert = SuperPositionalBertModel(config)
        self.bert.init_weights()

        self.task = tasks

    def forward(self, input_ids, attention_mask):
        output = self.bert(
            input_ids, token_type_ids=None, attention_mask=attention_mask
        )
        sequence_output, pooled_output = output.last_hidden_state, output.pooler_output
        # sequence_output = output.last_hidden_state
        # pooled_output = output.pooler_output

        return {self.task.name: self.task(sequence_output, pooled_output)} | {'sequence_output': sequence_output}
        # return {'sequence_output': sequence_output}
        # return sequence_output


class MolbertModel(pl.LightningModule):
    # def __init__(self, args: Namespace):
    def __init__(self, config):
        super().__init__()
        # self.save_hyperparameters(args)

        self.config = self.get_config(config)
        self.tasks = self.get_tasks(self.config)
        if len(self.tasks) == 0:
            raise ValueError('You did not specify any tasks... exiting.')

        self.model = FlexibleBertModel(self.config, nn.ModuleList(self.tasks))
        # self.model = FlexibleBertModel(self.config)

    def forward(self, molecule: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Performs one forward step for the model.

        Args:
            batch_inputs: contains a dictionary with model inputs, namely 'input_ids', 'token_type_ids' and
            'attention_mask'

        Returns:
            Returns dictionary of outputs, different depending on the model type and tasks
        """
        return self.model(**molecule)

    # def step(self, molecule, label, mode: str):
    #     """
    #     For a certain batch, performs a forward step and evaluates the losses
    #     Args:
    #         batch: Contains three components:
    #             - input dictionary for the batch with keys 'input_ids', 'token_type_ids' and 'attention_mask';
    #             - label dictionary of the expected outputs such as 'lm_label_ids', 'unmasked_lm_label_ids' and
    #             additional ones, depending on the tasks;
    #             - and an array of masks (should be all true) with the length of the true batch size
    #         mode: 'train', 'valid' or 'test'

    #     Returns:
    #         Returns dictionary of logs
    #     """
    #     batch_inputs, batch_labels = molecule, label

    #     y_hat = self.forward(batch_inputs)

    #     losses = self.evaluate_losses(batch_labels, y_hat)
    #     loss = torch.sum(torch.stack(list(losses.values())))

    #     tensorboard_logs = {f'{mode}_loss': loss, **losses}
    #     return {'loss': loss, f'{mode}_loss': loss, 'log': tensorboard_logs}

    # def evaluate_losses(self, batch_labels, batch_predictions):
    #     loss_dict = {task.name: task.compute_loss(batch_labels, batch_predictions) for task in self.tasks}
    #     return loss_dict

    def get_config(self):
        raise NotImplementedError

    def get_tasks(self, config):
        raise NotImplementedError
