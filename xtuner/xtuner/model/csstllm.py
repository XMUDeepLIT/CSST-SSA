from collections import OrderedDict
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from mmengine.config import Config, ConfigDict
from mmengine.model import BaseModel
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from xtuner.registry import BUILDER
from .modules import dispatch_modules
from .utils import (LoadWoInit, find_all_linear_names,
                    get_peft_model_state_dict, guess_load_checkpoint,
                    make_inputs_require_grad, traverse_dict)
from deepspeed.moe.layer import MoE
from torch.distributions.normal import Normal
import torch.nn.functional as F
from transformers.utils import ModelOutput, logging
from typing import Optional, Tuple, List
from torch.nn import CrossEntropyLoss
from xtuner.utils import IGNORE_INDEX, AUDIO_TOKEN_INDEX


def prepare_inputs_labels(
        llm: PreTrainedModel,
        input_ids: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        audio_tokens: Optional[torch.FloatTensor] = None,
        audio_lens: Optional[torch.FloatTensor] = None,
        audio_mask: Optional[torch.FloatTensor] = None):
    if audio_tokens is None:
        return {
            'input_ids': input_ids,
            'position_ids': position_ids,
            'attention_mask': attention_mask,
            'past_key_values': past_key_values,
            'inputs_embeds': None,
            'labels': labels
        }
    _labels = labels
    _position_ids = position_ids
    _attention_mask = attention_mask
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    if position_ids is None:
        position_ids = torch.arange(
            0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    if labels is None:
        labels = torch.full_like(input_ids, IGNORE_INDEX)

    # remove the padding using attention_mask -- TODO: double check
    input_ids = [
        cur_input_ids[cur_attention_mask]
        for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)
    ]
    labels = [
        cur_labels[cur_attention_mask]
        for cur_labels, cur_attention_mask in zip(labels, attention_mask)
    ]

    new_inputs_embeds = []
    new_labels = []
    cur_audio_idx = 0
    for batch_idx, cur_input_ids in enumerate(input_ids):
        num_audios = (cur_input_ids == AUDIO_TOKEN_INDEX).sum()
        if num_audios == 0:
            cur_audio_tokens = audio_tokens[cur_audio_idx]
            cur_inputs_embeds_1 = llm.get_input_embeddings()(cur_input_ids)
            cur_inputs_embeds = torch.cat(
                [cur_inputs_embeds_1, cur_audio_tokens[0:0]], dim=0)
            new_inputs_embeds.append(cur_inputs_embeds)
            new_labels.append(labels[batch_idx])
            cur_audio_idx += 1
            continue

        audio_token_indices = [-1] + torch.where(
            cur_input_ids == AUDIO_TOKEN_INDEX)[0].tolist() + [
                cur_input_ids.shape[0]
            ]
        cur_input_ids_noaudio = []
        cur_labels = labels[batch_idx]
        cur_labels_noaudio = []
        for i in range(len(audio_token_indices) - 1):
            cur_input_ids_noaudio.append(
                cur_input_ids[audio_token_indices[i] +
                              1:audio_token_indices[i + 1]])
            cur_labels_noaudio.append(cur_labels[audio_token_indices[i] +
                                                 1:audio_token_indices[i + 1]])
        split_sizes = [x.shape[0] for x in cur_labels_noaudio]
        cur_inputs_embeds = llm.get_input_embeddings()(
            torch.cat(cur_input_ids_noaudio))
        cur_inputs_embeds_no_audio = torch.split(
            cur_inputs_embeds, split_sizes, dim=0)

        cur_new_inputs_embeds = []
        cur_new_labels = []

        for i in range(num_audios + 1):
            cur_new_inputs_embeds.append(cur_inputs_embeds_no_audio[i])
            cur_new_labels.append(cur_labels_noaudio[i])
            if i == 0:
                prefix_len = cur_inputs_embeds_no_audio[i].shape[0]
            if i < num_audios:
                cur_audio_tokens = audio_tokens[cur_audio_idx]
                cur_audio_idx += 1
                cur_new_inputs_embeds.append(cur_audio_tokens)
                cur_new_labels.append(
                    torch.full((cur_audio_tokens.shape[0], ),
                               IGNORE_INDEX,
                               device=cur_labels.device,
                               dtype=cur_labels.dtype))

        cur_new_inputs_embeds = torch.cat(cur_new_inputs_embeds)
        cur_new_labels = torch.cat(cur_new_labels)

        new_inputs_embeds.append(cur_new_inputs_embeds)
        new_labels.append(cur_new_labels)

    # Combine them
    max_len = max(x.shape[0] for x in new_inputs_embeds)
    batch_size = len(new_inputs_embeds)

    new_inputs_embeds_padded = []
    new_labels_padded = torch.full((batch_size, max_len),
                                   IGNORE_INDEX,
                                   dtype=new_labels[0].dtype,
                                   device=new_labels[0].device)
    attention_mask = torch.zeros((batch_size, max_len),
                                 dtype=attention_mask.dtype,
                                 device=attention_mask.device)
    position_ids = torch.zeros((batch_size, max_len),
                               dtype=position_ids.dtype,
                               device=position_ids.device)

    # remain debug
    if audio_lens is None and audio_tokens.shape[0] == 1:
        audio_lens = [audio_tokens.shape[1]]
    max_audio_len = max(audio_lens)
    for i, (cur_new_embed, cur_new_labels, audio_len) in enumerate(
            zip(new_inputs_embeds, new_labels, audio_lens)):
        cur_len = cur_new_embed.shape[0]
        new_inputs_embeds_padded.append(
            torch.cat((cur_new_embed,
                       torch.zeros((max_len - cur_len, cur_new_embed.shape[1]),
                                   dtype=cur_new_embed.dtype,
                                   device=cur_new_embed.device)),
                      dim=0))
        if cur_len > 0:
            new_labels_padded[i, :cur_len] = cur_new_labels
            attention_mask[i, :cur_len] = True
            attention_mask[i, (prefix_len + audio_len):(prefix_len +
                                                        max_audio_len)] = False
            position_ids[i, :cur_len] = torch.arange(
                0,
                cur_len,
                dtype=position_ids.dtype,
                device=position_ids.device)

    new_inputs_embeds = torch.stack(new_inputs_embeds_padded, dim=0)

    if _labels is None:
        new_labels = None
    else:
        new_labels = new_labels_padded

    if _attention_mask is None:
        attention_mask = None
    else:
        attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

    if _position_ids is None:
        position_ids = None

    return {
        'input_ids': None,
        'position_ids': position_ids,
        'attention_mask': attention_mask,
        'past_key_values': past_key_values,
        'inputs_embeds': new_inputs_embeds,
        'labels': new_labels
    }



@dataclass
class CalculatorOutput(ModelOutput):
    hidden_states: Optional[torch.FloatTensor] = None
    num_dropped_tokens: Optional[int] = None
    fake_loss: Optional[torch.Tensor] = None

@dataclass
class MoEMlpOutput(ModelOutput):
    hidden_states: Optional[torch.FloatTensor] = None
    balance_loss: Optional[torch.FloatTensor] = None
    lang_loss: Optional[torch.FloatTensor] = None
    num_dropped_tokens: Optional[int] = None
    gate_load: Optional[torch.LongTensor] = None
    gate_importance: Optional[torch.FloatTensor] = None
    logits_gate: Optional[torch.FloatTensor] = None
    expert2tokens: Optional[dict] = None

class TopKBalancedNoisyGate(nn.Module):
    def __init__(
        self,
        input_size,
        num_experts,
        num_selects,
        gate_network="mlp",
        use_softmax=True,
        use_balance=True,
        use_lang=True,
        balance_loss_weight=1e-1,
        lang_loss_weight=1e-1,
        add_noise=True,
        noise_epsilon=1e-2,
    ):
        super(TopKBalancedNoisyGate, self).__init__()
        assert num_selects <= num_experts
        self.input_size = input_size
        self.num_experts = num_experts
        self.num_selects = num_selects
        self.gate_network_type = gate_network
        self.gate_network = self.get_gate_network(gate_network, input_size, num_experts)

        self.use_softmax = use_softmax
        self.softmax = nn.Softmax(1)

        self.use_balance = use_balance
        self.use_lang = use_lang
        self.balance_loss_weight = balance_loss_weight
        self.lang_loss_weight = lang_loss_weight

        # add_noise
        self.add_noise = add_noise
        self.noise_epsilon = noise_epsilon
        self.warned = False
        if self.add_noise:
            self.weight_noise = nn.Linear(input_size, num_experts, bias=False)
            self.weight_noise.weight.data = torch.zeros(
                (num_experts, input_size),
                requires_grad=True,
                device=self.weight_noise.weight.data.device,
                dtype=self.weight_noise.weight.data.dtype,
            )
            self.mean = 0.0
            self.std = 1.0
            self.normal = Normal(self.mean, self.std)
            self.softplus = nn.Softplus()

        self.reset_parameters()

    def get_gate_network(self, gate_type, input_size, num_experts):
        gate_type = gate_type.lower()

        if gate_type == "linear":
            gate_network = nn.Linear(input_size, num_experts, bias=False)
            nn.init.zeros_(gate_network.weight)
        elif gate_type == "mlp":
            gate_network = torch.nn.Sequential(
                torch.nn.Linear(input_size, num_experts, bias=False),
                torch.nn.Tanh(),
                torch.nn.Linear(num_experts, num_experts, bias=False),
            )
        else:
            raise ValueError(f'Unexpected gate_type: {gate_type}.')

        return gate_network

    def reset_gate_network(self):
        if "gate_network_type" not in vars(self):
            raise KeyError(f"{type(self)} does not have a gate network.")
        else:
            self.gate_network = self.get_gate_network(
                self.gate_network_type, self.input_size, self.num_experts
            )

    def reset_parameters(self):
        if self.add_noise:
            nn.init.zeros_(self.weight_noise.weight)

    def cv_squared(self, x, eps=1e-10):
        """The squared coefficient of variation of a sample.
        Useful as a loss to encourage a positive distribution to be more uniform.
        Epsilons added for numerical stability.
        Returns 0 for an empty Tensor.
        Args:
        x: a `Tensor`.
        Returns:
        a `Scalar`.s
        """
        if x.shape[0] == 1:
            return torch.tensor(0.0, device=x.device)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def forward(self, x, lang_label=None, group_size=None, eps=1e-8):
        logits_gate = self.gate_network(x)
        if self.training and self.add_noise:
            noise_mm = self.weight_noise(x)
            noise_control = self.softplus(noise_mm) + self.noise_epsilon
            logits_noise = torch.randn_like(logits_gate) * noise_control
            logits = logits_gate + logits_noise
        else:
            logits = logits_gate

        top_logits, top_indices = logits.topk(min(self.num_selects + 1, self.num_experts), dim=1)
        top_k_logits = top_logits[:, :self.num_selects]
        top_k_indices = top_indices[:, :self.num_selects]
        top_k_scores = self.softmax(top_k_logits.to(torch.float32)) if self.use_softmax else top_k_logits
        top_k_scores = top_k_scores.to(logits.dtype)

        zeros = torch.zeros_like(logits, requires_grad=True, device=logits.device)
        scores_filtered = zeros.scatter(dim=1, index=top_k_indices, src=top_k_scores)  # shape(batch_size, num_experts)
        importance = scores_filtered.sum(0)  # shape(num_experts)

        if self.training:
            if self.add_noise and self.num_selects != self.num_experts:
                batch_size = top_logits.size(0)
                m = top_logits.size(1)
                top_values_flat = top_logits.flatten()
                threshold_positions_if_in = torch.arange(batch_size, device=x.device) * m + self.num_selects
                threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)
                is_in = torch.gt(logits_noise, threshold_if_in)
                threshold_positions_if_out = threshold_positions_if_in - 1
                threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_out), 1)
                # is each value currently in the top k.
                prob_if_in = self.normal.cdf((logits_gate - threshold_if_in) / noise_control)
                prob_if_out = self.normal.cdf((logits_gate - threshold_if_out) / noise_control)
                prob = torch.where(is_in, prob_if_in, prob_if_out)
                load = prob.sum(0)
            else:
                load = (scores_filtered > 0).sum(0)
                if not self.add_noise and not self.warned:
                    print('Gradient-trackable implementation for load calculation is only available when "add_noise=True". '
                                  'Training without noise will block the gradient from "load" path and lead to inconsistency in optimization objectives.')
                    self.warned = True
        else:
            load = (scores_filtered > 0).sum(0)
        if self.training and lang_label is not None and self.use_lang:
            if self.add_noise:
                lang_loss = self.masked_zero_label_loss(prob, lang_label)
            else:
                lang_loss = self.masked_zero_label_loss(torch.softmax(logits, dim=-1), lang_label)
            lang_loss *= self.lang_loss_weight
        else:
            lang_loss = torch.tensor(-100.0, device=x.device)

        if self.use_balance and self.training:
            if lang_label is not None and self.use_lang:
                mask_values = torch.gather(lang_label, dim=1, index=top_k_indices)
                mask_values = mask_values.flatten()
                indices = top_k_indices.flatten()
                load = torch.zeros(lang_label.shape[1]).to(lang_label)
                load.scatter_add_(0, indices, mask_values)
                split_loads = load.split(group_size)
                if self.add_noise:
                    group_prob = (prob * lang_label).sum(0)
                else:
                    group_prob = (torch.softmax(logits, dim=-1) * lang_label).sum(0)
                split_probs = group_prob.split(group_size)
                balance_loss = sum(group_size * torch.sum((prob/(eps + prob.sum())) * (load/(eps + load.sum()))) for prob, load in zip(split_probs, split_loads))
                balance_loss = balance_loss * self.balance_loss_weight
            else:
                if self.add_noise:
                    balance_loss = self.num_experts * torch.sum((prob.sum(dim=0)/(eps + prob.sum())) * (load/(eps + load.sum())))
                else:
                    prob = torch.softmax(logits, dim=-1)
                    balance_loss = self.num_experts * torch.sum((prob.sum(dim=0)/(eps + prob.sum())) * (load/(eps + load.sum())))
                balance_loss = balance_loss * self.balance_loss_weight
        else:
            balance_loss = torch.tensor(-100.0, device=x.device)

        return {
            "topK_indices": top_k_indices,
            "topK_scores": top_k_scores,
            "balance_loss": balance_loss,
            "lang_loss": lang_loss if lang_loss is not None else None,
            "load": load,
            "importance": importance,
            "logits_gate": logits_gate
        }

    def masked_zero_label_loss(self, probs: torch.Tensor, labels: torch.Tensor, smooth: float = 0.1, eps: float = 1e-8) -> torch.Tensor:
        labels = labels.to(probs)
        mask = (labels == 0)
        p0 = 1 - probs + eps
        p1 = probs + eps
        nll = -((1 - smooth) * torch.log(p0) + smooth * torch.log(p1))
        masked_loss = nll * mask.float()
        valid_count = mask.sum().float() + eps
        return masked_loss.sum() / valid_count

class LinearGLUExperts(nn.Module):
    """
    Modified from transformers.models.llama.modeling_llama.LlamaMLP
    """

    __constants__ = [
        "bias",
        "in_features",
        "hidden_features",
        "out_features",
        "hidden_act",
        "num_experts",
        "size_experts",
    ]

    def __init__(
        self,
        in_features,
        hidden_features,
        out_features,
        hidden_act,
        num_experts,
        size_experts=None,
        bias=True,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super(LinearGLUExperts, self).__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.hidden_act = hidden_act
        self.num_experts = num_experts

        if size_experts is None:
            # all experts share the same number of hidden neurons
            assert hidden_features % num_experts == 0
            size_per_expert = hidden_features // num_experts
            size_experts = [size_per_expert for _ in range(num_experts)]
        else:
            # use specified expert sizes
            assert (
                len(size_experts) == num_experts
                and sum(size_experts) == hidden_features
            )
        self.size_experts = size_experts

        self.act_fn = ACT2FN[hidden_act]

        self.weight_gate = nn.ParameterList()
        self.weight_up = nn.ParameterList()
        self.weight_down = nn.ParameterList()

        for i in range(num_experts):
            # this matrix will be transposed when performing linear forwarding
            this_expert_weight_gate = nn.Parameter(
                torch.empty((size_experts[i], in_features), **factory_kwargs)
            )
            # this matrix will be transposed when performing linear forwarding
            this_expert_weight_up = nn.Parameter(
                torch.empty((size_experts[i], in_features), **factory_kwargs)
            )
            # this matrix will be transposed when performing linear forwarding
            this_expert_weight_down = nn.Parameter(
                torch.empty((out_features, size_experts[i]), **factory_kwargs)
            )
            self.weight_gate.append(this_expert_weight_gate)
            self.weight_up.append(this_expert_weight_up)
            self.weight_down.append(this_expert_weight_down)

        if bias:
            self.bias_gate = nn.ParameterList()
            self.bias_up = nn.ParameterList()
            self.bias_down = nn.ParameterList()

            for i in range(num_experts):
                this_expert_bias_gate = nn.Parameter(
                    torch.empty((size_experts[i],), **factory_kwargs)
                )
                this_expert_bias_up = nn.Parameter(
                    torch.empty((size_experts[i],), **factory_kwargs)
                )
                this_expert_bias_down = nn.Parameter(
                    torch.empty((out_features,), **factory_kwargs)
                )
                self.bias_gate.append(this_expert_bias_gate)
                self.bias_up.append(this_expert_bias_up)
                self.bias_down.append(this_expert_bias_down)
        else:
            self.register_parameter("bias_gate", None)
            self.register_parameter("bias_up", None)
            self.register_parameter("bias_down", None)

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.weight_gate[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.weight_up[i], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.weight_down[i], a=math.sqrt(5))
            if self.bias_gate is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_gate[i])
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.bias_gate[i], -bound, bound)
            if self.bias_up is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_up[i])
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.bias_up[i], -bound, bound)
            if self.bias_down is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_down[i])
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.bias_down[i], -bound, bound)

    def forward(self, input, i):
        gate = self.act_fn(
            F.linear(
                input,
                self.weight_gate[i],
                self.bias_gate[i] if self.bias_gate is not None else None,
            )
        )
        up = F.linear(
            input,
            self.weight_up[i],
            self.bias_up[i] if self.bias_up is not None else None,
        )
        down = F.linear(
            gate * up,
            self.weight_down[i],
            self.bias_down[i] if self.bias_down is not None else None,
        )
        return down

    def extra_repr(self):
        return (
            "in_features={}, hidden_features={}, out_features={}, hidden_act={},"
            " num_experts={}, size_experts={}, bias={}".format(
                self.in_features,
                self.hidden_features,
                self.out_features,
                self.hidden_act,
                self.num_experts,
                self.size_experts,
                self.bias_gate is not None,
            )
        )


class LinearExperts(nn.Module):
    __constants__ = [
        "bias",
        "in_features",
        "out_features",
        "hidden_act",
        "num_experts",
    ]

    def __init__(
        self,
        in_features,
        out_features,
        num_experts,
        bias=True,
        device=None,
        dtype=None,
        src_linear_layer=None,
        tgt_linear_layer=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super(LinearExperts, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts

        self.linears = nn.ParameterList()
        for _ in range(num_experts):
            linear_expert = nn.Parameter(
                torch.empty((self.out_features, self.in_features), **factory_kwargs)
            )
            self.linears.append(linear_expert)

        if bias:
            self.linears_bias = nn.ParameterList()
            for _ in range(num_experts):
                linear_expert_bias = nn.Parameter(
                    torch.empty((self.out_features,), **factory_kwargs)
                )
                self.linears_bias.append(linear_expert_bias)

        else:
            self.register_parameter("linears_bias", None)
        if src_linear_layer and tgt_linear_layer:
            self.set_parameters(src_linear_layer, tgt_linear_layer)
        else:
            self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_uniform_(self.linears[i], a=math.sqrt(5))

            if self.linears_bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.linears[i])
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.linears_bias[i], -bound, bound)

    def set_parameters(self, src_linear_layer, tgt_linear_layer):
        for i in range(self.num_experts // 2):
            self.linears[i].data.copy_(src_linear_layer.weight.data)
            if self.linears_bias is not None:
                assert src_linear_layer.bias is not None
                self.linears_bias[i].data.copy_(src_linear_layer.bias.data)
        for i in range(self.num_experts // 2, self.num_experts):
            self.linears[i].data.copy_(tgt_linear_layer.weight.data)
            if self.linears_bias is not None:
                assert tgt_linear_layer.bias is not None
                self.linears_bias[i].data.copy_(tgt_linear_layer.bias.data)

    def forward(self, input, i):
        output = F.linear(
                input,
                self.linears[i],
                self.linears_bias[i] if self.linears_bias is not None else None,
        )

        return output

    def extra_repr(self):
        return (
            "in_features={}, out_features={},"
            " num_experts={}, bias={}".format(
                self.in_features,
                self.out_features,
                self.num_experts,
                self.linears_bias is not None,
            )
        )



class UniversalCalculator(nn.Module):
    def __init__(
        self,
        experts: LinearGLUExperts,
        multiply_gate_scores=True,
        score_scale_factor=1.0,
        add_weight_norm: bool = False,
    ):
        super(UniversalCalculator, self).__init__()
        self.experts = experts
        self.multiply_gate_scores = multiply_gate_scores
        self.score_scale_factor = score_scale_factor
        self.num_experts = experts.num_experts
        self.mlp_norm = None
        if multiply_gate_scores and add_weight_norm:
            raise NotImplementedError

    def reset_experts(self):
        self.experts.reset_parameters()

    def forward(
        self, x, topK_indices, topK_scores, expert_batch_size=None, **kwargs
    ) -> CalculatorOutput:
        batch_size = topK_indices.size(0)  # topK_indices: (bsz*seq_len, num_selects)
        num_selects = topK_indices.size(1)
        topK_indices = topK_indices.flatten()  # shape(batch_size*num_selects)
        topK_scores = topK_scores.flatten()  # shape(batch_size*num_selects)
        batch_indices = torch.arange(
            batch_size, device=topK_scores.device
        ).repeat_interleave(num_selects)

        _, index_sorted_topK_indices = topK_indices.sort(0)

        sorted_topK_scores = topK_scores.index_select(0, index_sorted_topK_indices)
        sorted_batch_indices = batch_indices.index_select(0, index_sorted_topK_indices)

        if expert_batch_size is None:
            expert_batch_size = topK_indices.bincount(
                minlength=self.num_experts
            ).tolist()

        sorted_x = x.index_select(0, sorted_batch_indices)
        split_x = torch.split(sorted_x, expert_batch_size, dim=0)

        expert_outputs = [
            self.experts(split_x[i], i)
            for i in range(self.num_experts)
            if split_x[i].shape[0] > 0
        ]
        fake_loss = torch.tensor(0.0, device=x.device)

        for i in range(self.num_experts):
            if split_x[i].shape[0] == 0:
                fake_loss += (self.experts.linears[i] * 0).sum()
                if self.experts.linears_bias is not None:
                    fake_loss += (self.experts.linears_bias[i] * 0).sum()

        cat_expert_outputs = torch.cat(expert_outputs, 0)
        output_dim = cat_expert_outputs.size(1)
        if self.multiply_gate_scores:
            if self.mlp_norm is None:
                cat_expert_outputs = torch.mul(
                    cat_expert_outputs,
                    sorted_topK_scores.reshape(-1, 1) * self.score_scale_factor,
                )
                # cat_expert_outputs = torch.mul(cat_expert_outputs, sorted_topK_scores.reshape(-1, 1) * 1.0)
            else:
                cat_expert_outputs = torch.mul(
                    cat_expert_outputs, sorted_topK_scores.reshape(-1, 1)
                )
                cat_expert_outputs = self.mlp_norm(cat_expert_outputs)

        zeros = torch.zeros(
            (batch_size, output_dim),
            device=cat_expert_outputs.device,
            dtype=cat_expert_outputs.dtype,
        )
        y = zeros.index_add(0, sorted_batch_indices, cat_expert_outputs)

        return CalculatorOutput(hidden_states=y, num_dropped_tokens=torch.tensor(-1.0), fake_loss=fake_loss)


class BaseMoELayer(nn.Module):
    def __init__(self):
        super(BaseMoELayer, self).__init__()

        self.gate: TopKBalancedNoisyGate
        self.calculator: UniversalCalculator

    def _create_gate(self, **kwargs):
        self.gate = TopKBalancedNoisyGate(
            self.input_size,
            self.num_experts,
            self.num_selects,
            gate_network=kwargs.get("gate_network", "mlp"),
            use_softmax=kwargs.get("gate_use_softmax", True),
            use_balance=kwargs.get("gate_use_balance", True),
            use_lang=kwargs.get("gate_use_lang", True),
            lang_loss_weight=kwargs.get("gate_lang_loss_weight", 1e-1),
            balance_loss_weight=kwargs.get("gate_balance_loss_weight", 1e-1),
            add_noise=kwargs.get("gate_add_noise", True),
            noise_epsilon=kwargs.get("gate_noise_epsilon", 1e-2),
        )

    def _create_calculator(self, experts, **kwargs):
        self.calculator = UniversalCalculator(
            experts,
            multiply_gate_scores=kwargs.get("multiply_gate_scores", True),
            score_scale_factor=kwargs.get("score_scale_factor", 1.0),
            add_weight_norm=kwargs.get("add_weight_norm", False),
        )


    def forward(self, x, attention_mask=None, lang_label=None, group_size=None) -> MoEMlpOutput:
        original_shape = x.shape[:-1]
        x = x.reshape(-1, self.input_size)
        flattened_mask = None
        if attention_mask is not None and len(attention_mask.shape) == 2:
            flattened_mask = attention_mask.flatten()
            flattened_shape = flattened_mask.shape
            x = x[flattened_mask.bool()]
            if lang_label is not None:
                lang_label = lang_label.to(flattened_mask.device)
                lang_label = lang_label[flattened_mask.bool()]


        gate_outputs: dict = self.gate(x, lang_label, group_size)
        calc_outs: CalculatorOutput = self.calculator(x, **gate_outputs)

        y = calc_outs.hidden_states
        expert2tokens = None
        if flattened_mask is not None:
            y = torch.zeros(flattened_shape + (self.output_size,), dtype=x.dtype, device=x.device)  # (batch_size*seq_len, output_size)
            y[flattened_mask.bool()] = calc_outs.hidden_states  # (non_padding_num, output_size)
        y = y.reshape(original_shape + (self.output_size,))

        return MoEMlpOutput(
            hidden_states=y,
            balance_loss=gate_outputs.get("balance_loss"),
            lang_loss=gate_outputs.get("lang_loss") + calc_outs.fake_loss,
            num_dropped_tokens=calc_outs.num_dropped_tokens,
            gate_load=gate_outputs.get("load", torch.tensor(-1)),
            gate_importance=gate_outputs.get("importance", torch.tensor(-1)),
            logits_gate=gate_outputs.get("logits_gate"),
            expert2tokens=expert2tokens,
        )

    def reset_gate_network(self):
        self.gate.reset_gate_network()

    def reset_experts(self):
        self.calculator.reset_experts()


class LinearGLUMoELayer(BaseMoELayer):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        hidden_act,
        num_experts,
        num_selects,
        size_experts=None,
        bias=True,
        **kwargs,
    ):
        super(LinearGLUMoELayer, self).__init__()
        assert num_selects <= num_experts
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.hidden_act = hidden_act
        self.num_experts = num_experts
        self.num_selects = num_selects
        self.size_experts = size_experts
        self.bias = bias

        experts = LinearGLUExperts(
            input_size,
            hidden_size,
            output_size,
            hidden_act,
            num_experts,
            size_experts=size_experts,
            bias=bias,
        )

        self._create_gate(**kwargs)
        self._create_calculator(experts, **kwargs)


class LinearMoELayer(BaseMoELayer):
    def __init__(
        self,
        input_size,
        output_size,
        num_experts,
        num_selects,
        bias=True,
        **kwargs,
    ):
        super(LinearMoELayer, self).__init__()
        assert num_selects <= num_experts
        self.input_size = input_size
        self.output_size = output_size
        self.num_experts = num_experts
        self.num_selects = num_selects
        self.bias = bias

        experts = LinearExperts(
            input_size,
            output_size,
            num_experts,
            bias=bias,
            src_linear_layer=kwargs['src_linear_layer'] if 'src_linear_layer' in kwargs else None,
            tgt_linear_layer=kwargs['tgt_linear_layer'] if 'tgt_linear_layer' in kwargs else None,
        )

        self._create_gate(**kwargs)
        self._create_calculator(experts, **kwargs)


class MoEAudioProjectorConfig(PretrainedConfig):
    # model_type = 'projector'
    # _auto_class = 'AutoConfig'

    def __init__(
        self,
        audio_hidden_size=4096,
        llm_hidden_size=4096,
        depth=2,
        num_experts=6,
        num_selects=3,
        hidden_act='gelu',
        bias=True,
        **kwargs,
    ):
        self.audio_hidden_size = audio_hidden_size
        self.llm_hidden_size = llm_hidden_size
        self.depth = depth
        self.num_experts = num_experts
        self.num_selects = num_selects
        self.hidden_act = hidden_act
        self.bias = bias
        super().__init__(**kwargs)


class AudioProjectorConfig(PretrainedConfig):
    # model_type = 'projector'
    # _auto_class = 'AutoConfig'

    def __init__(
        self,
        audio_hidden_size=4096,
        llm_hidden_size=4096,
        depth=2,
        hidden_act='gelu',
        bias=True,
        **kwargs,
    ):
        self.audio_hidden_size = audio_hidden_size
        self.llm_hidden_size = llm_hidden_size
        self.depth = depth
        self.hidden_act = hidden_act
        self.bias = bias
        super().__init__(**kwargs)


class AudioEncoder(PreTrainedModel):
    # _auto_class = 'AutoModel'
    # config_class = AudioProjectorConfig
    # base_model_prefix = 'model'
    supports_gradient_checkpointing = True

    def __init__(self, config: AudioProjectorConfig, **kwargs) -> None:
        super().__init__(config)
        self.gradient_checkpointing = False
        print('*' * 30)
        print(config.audio_hidden_size, config.llm_hidden_size)
        modules = [nn.Linear(config.audio_hidden_size, config.llm_hidden_size)]
        for _ in range(1, config.depth):
            modules.append(ACT2FN[config.hidden_act])
            modules.append(
                nn.Linear(
                    config.llm_hidden_size,
                    config.llm_hidden_size,
                    bias=config.bias))
        self.model = nn.Sequential(*modules)

    def enable_input_require_grads(self):

        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)

        self.model.register_forward_hook(make_inputs_require_grad)

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, AudioProjectorConfig):
            module.gradient_checkpointing = value

    def forward(self, x):
        if self.gradient_checkpointing and self.training:
            layer_outputs = torch.utils.checkpoint.checkpoint(self.model, x)
        else:
            layer_outputs = self.model(x)
        return layer_outputs


class LambdaLayer(nn.Module):
    def __init__(self, func):
        super(LambdaLayer, self).__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

class MoEAudioEncoder(PreTrainedModel):
    # _auto_class = 'AutoModel'
    # config_class = MoEAudioProjectorConfig
    # base_model_prefix = 'model'
    supports_gradient_checkpointing = True

    def __init__(self, config: MoEAudioProjectorConfig, **kwargs) -> None:
        super().__init__(config)
        self.gradient_checkpointing = False
        print('*' * 30)
        self.layers = nn.ModuleList([LinearMoELayer(config.audio_hidden_size, config.llm_hidden_size, 
                                  num_experts=config.num_experts, num_selects=config.num_selects, bias=config.bias, 
                                  src_linear_layer=kwargs['src_projector'].model[0] if 'src_projector' in kwargs else None,
                                  tgt_linear_layer=kwargs['tgt_projector'].model[0] if 'tgt_projector' in kwargs else None,
                                  gate_add_noise=kwargs['gate_add_noise'] if 'gate_add_noise' in kwargs else True,
                                  gate_use_balance=kwargs['gate_use_balance'] if 'gate_use_balance' in kwargs else True,
                                  gate_use_lang=kwargs['gate_use_lang'] if 'gate_use_lang' in kwargs else True,
                                  )])
        for _ in range(1, config.depth):
            self.layers.append(ACT2FN[config.hidden_act])
            self.layers.append(LinearMoELayer(config.llm_hidden_size, config.llm_hidden_size, 
                                  num_experts=config.num_experts, num_selects=config.num_selects, bias=config.bias, 
                                  src_linear_layer=kwargs['src_projector'].model[2 * _] if 'src_projector' in kwargs else None,
                                  tgt_linear_layer=kwargs['tgt_projector'].model[2 * _] if 'tgt_projector' in kwargs else None,
                                  gate_add_noise=kwargs['gate_add_noise'] if 'gate_add_noise' in kwargs else True,
                                  gate_use_balance=kwargs['gate_use_balance'] if 'gate_use_balance' in kwargs else True,
                                  gate_use_lang=kwargs['gate_use_lang'] if 'gate_use_lang' in kwargs else True,
                                  ))
    def enable_input_require_grads(self):
        def make_inputs_require_grad(module, input, output):
            output['hidden_states'].requires_grad_(True)
        self.layers[-1].register_forward_hook(make_inputs_require_grad)

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, MoEAudioProjectorConfig):
            module.gradient_checkpointing = value

    def forward(self, x, attention_mask=None, lang_label=None, group_size=None):
        balance_loss = 0
        lang_loss = 0
        logits_gate = []
        for layer in self.layers:
            if isinstance(layer, LinearMoELayer):
                output = layer(x, attention_mask = attention_mask, lang_label = lang_label, group_size = group_size)
                x=output['hidden_states']
                balance_loss+=output['balance_loss']
                lang_loss+=output['lang_loss']
                logits_gate.append(output['logits_gate'])
            else:
                x = layer(x)
        return x, balance_loss, lang_loss, logits_gate


class CSSTLLMModel(BaseModel):
    def __init__(
        self,
        llm,
        speech_encoder,
        lang_dict,
        num_experts=6,
        num_selects=3,
        freeze_llm=False,
        freeze_speech_encoder=False,
        freeze_projector=False,
        pretrained_pth=None,
        projector_depth=2,
        llm_lora=None,
        speech_encoder_lora=None,
        use_activation_checkpointing=True,
        is_moe_projector=False,
        gate_add_noise=True,
        gate_use_balance=True,
        gate_use_lang=True,
        use_transfer_loss=True,
    ):
        super().__init__()
        self.gate_use_balance = gate_use_balance
        self.freeze_llm = freeze_llm
        self.freeze_speech_encoder = freeze_speech_encoder
        self.freeze_projector = freeze_projector
        with LoadWoInit():
            self.llm = self._build_from_cfg_or_module(llm)
            self.speech_encoder = self._build_from_cfg_or_module(
                speech_encoder)
        self.speech_encoder = self.speech_encoder.encoder
        self.lang_dict = lang_dict
        self.label_to_idx = {self.lang_dict['src_lang']: 0, self.lang_dict['tgt_lang']: 1}
        assert num_experts % len(lang_dict) == 0
        self.group_size = int(num_experts / len(lang_dict))
        self.is_moe_projector = is_moe_projector
        self.use_transfer_loss = use_transfer_loss

        self.llm.config.use_cache = False
        dispatch_modules(self.llm)

        if self.freeze_llm:
            self.llm.requires_grad_(False)
        if self.freeze_speech_encoder:
            self.speech_encoder.requires_grad_(False)

        self.use_llm_lora = llm_lora is not None
        self.use_speech_encoder_lora = speech_encoder_lora is not None

        if self.use_llm_lora:
            self._prepare_llm_for_lora(llm_lora, use_activation_checkpointing)
        if self.use_speech_encoder_lora:
            self._prepare_speech_encoder_for_lora(
                speech_encoder_lora, use_activation_checkpointing)

        if pretrained_pth is not None:
            pretrained_state_dict = guess_load_checkpoint(pretrained_pth)
            if 'module' in pretrained_state_dict.keys():
                pretrained_state_dict = pretrained_state_dict['module']
            if any('projector.layers' in key for key in pretrained_state_dict.keys()):
                projector_config = MoEAudioProjectorConfig(
                    audio_hidden_size=self.speech_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                        depth=projector_depth, num_experts = num_experts, num_selects = num_selects)
                self.projector = MoEAudioEncoder(projector_config, gate_add_noise=gate_add_noise, 
                                                 gate_use_balance=gate_use_balance, gate_use_lang=gate_use_lang).to(
                        self.speech_encoder.dtype)
                is_moe_projector = True
            elif any('src_projector.model' in key for key in pretrained_state_dict.keys()):
                projector_config = AudioProjectorConfig(
                    audio_hidden_size=self.speech_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                    depth=projector_depth)
                self.src_projector = AudioEncoder(projector_config).to(
                    self.speech_encoder.dtype)
                self.tgt_projector = AudioEncoder(projector_config).to(
                    self.speech_encoder.dtype)
            else:
                raise NotImplementedError
            out_str = self.load_state_dict(pretrained_state_dict, strict=False)
            if not hasattr(self, "projector") and is_moe_projector and any('src_projector.model' in key for key in pretrained_state_dict.keys()):
                projector_config = MoEAudioProjectorConfig(
                    audio_hidden_size=self.speech_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                        depth=projector_depth, num_experts = num_experts, num_selects = num_selects)
                self.projector = MoEAudioEncoder(projector_config, src_projector = self.src_projector, tgt_projector = self.tgt_projector,
                                                 gate_add_noise = gate_add_noise, gate_use_balance=gate_use_balance, gate_use_lang=gate_use_lang).to(
                        self.speech_encoder.dtype)
                del self.src_projector
                del self.tgt_projector
            print(f'Load pretrained weight from {pretrained_pth}')
        else:
            if is_moe_projector:
                projector_config = MoEAudioProjectorConfig(
                    audio_hidden_size=self.speech_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                        depth=projector_depth, num_experts = num_experts, num_selects = num_selects)
                self.projector = MoEAudioEncoder(projector_config, gate_add_noise=gate_add_noise, gate_use_balance=gate_use_balance, gate_use_lang=gate_use_lang).to(
                        self.speech_encoder.dtype)
            else:
                projector_config = AudioProjectorConfig(
                    audio_hidden_size=self.speech_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                    depth=projector_depth)
                self.src_projector = AudioEncoder(projector_config).to(
                    self.speech_encoder.dtype)
                self.tgt_projector = AudioEncoder(projector_config).to(
                    self.speech_encoder.dtype)
        if self.freeze_projector:
            if hasattr(self, "projector"):
                self.projector.requires_grad_(False)
        if use_activation_checkpointing:
            # For backward compatibility
            if hasattr(self.llm, 'enable_input_require_grads'):
                print("self.llm enable_input_require_grads")
                self.llm.enable_input_require_grads()
            else:
                self.llm.get_input_embeddings().register_forward_hook(
                    make_inputs_require_grad)
            if hasattr(self.speech_encoder, 'enable_input_require_grads'):
                print("self.speech_encoder enable_input_require_grads")
                self.speech_encoder.enable_input_require_grads()
            else:
                self.speech_encoder.get_input_embeddings(
                ).register_forward_hook(make_inputs_require_grad)
            # if hasattr(self.projector, 'enable_input_require_grads'):
                # self.projector.enable_input_require_grads()

            # enable gradient (activation) checkpointing for memory efficiency
            self.gradient_checkpointing_enable()

        self._is_init = True

    def _parse_lora_config(self, lora_config):
        if isinstance(lora_config, dict) or isinstance(
                lora_config, Config) or isinstance(lora_config, ConfigDict):
            lora_config = BUILDER.build(lora_config)
        return lora_config

    def gradient_checkpointing_enable(self):
        self.activation_checkpointing_enable()

    def activation_checkpointing_enable(self):
        self.llm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        self.speech_encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        if self.is_moe_projector:
            self.projector.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        else:
            self.src_projector.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            self.tgt_projector.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})

    def gradient_checkpointing_disable(self):
        self.activation_checkpointing_disable()

    def activation_checkpointing_disable(self):
        self.llm.gradient_checkpointing_disable()
        self.speech_encoder.gradient_checkpointing_disable()
        if self.is_moe_projector:
            self.projector.gradient_checkpointing_disable()
        else:
            self.src_projector.gradient_checkpointing_disable()
            self.tgt_projector.gradient_checkpointing_disable()

    def init_weights(self):
        pass

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        to_return = OrderedDict()
        # Step 1. speech_encoder
        if self.use_speech_encoder_lora:
            to_return.update(
                get_peft_model_state_dict(
                    self.speech_encoder, state_dict=state_dict))
        elif not self.freeze_speech_encoder:
            # to_return.update({
            #     k: v
            #     for k, v in state_dict.items() if 'speech_encoder.' in k
            # })
            to_return.update({
                k: v
                for k, v in state_dict.items()
            })
        # Step 2. LLM
        if self.use_llm_lora:
            to_return.update(
                get_peft_model_state_dict(self.llm, state_dict=state_dict))
        elif not self.freeze_llm:
            to_return.update(
                {k: v
                 for k, v in state_dict.items() if 'llm.' in k})
        # Step 3. Projector
        to_return.update(
            {k: v
             for k, v in state_dict.items() if 'projector.' in k})
        return to_return

    def _build_from_cfg_or_module(self, cfg_or_mod):
        if isinstance(cfg_or_mod, nn.Module):
            return cfg_or_mod
        elif isinstance(cfg_or_mod, dict):
            traverse_dict(cfg_or_mod)
            return BUILDER.build(cfg_or_mod)
        else:
            raise NotImplementedError

    def _prepare_llm_for_lora(self,
                              lora_config,
                              use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        self.llm = prepare_model_for_kbit_training(
            self.llm, use_activation_checkpointing)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.llm)
            lora_config.target_modules = modules
        self.llm = get_peft_model(self.llm, lora_config)

    def _prepare_speech_encoder_for_lora(self,
                                         lora_config,
                                         use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.speech_encoder)
            lora_config.target_modules = modules
        self.speech_encoder = get_peft_model(self.speech_encoder, lora_config)



    def forward(self, data, data_samples=None, mode='loss', idx=None, max_idx=None):
        if 'audio_tokens' in data:
            data['audio_tokens'] = data['audio_tokens'].to(
                 self.speech_encoder.conv1.weight.dtype)
            batch_size = data['audio_tokens'].shape[0]
            audio_outputs = self.speech_encoder(
                data['audio_tokens'],
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            ).last_hidden_state
            data['audio_lens'] = torch.where(audio_outputs.shape[1]<=data['audio_lens'], audio_outputs.shape[1], data['audio_lens'])
            audio_outputs = audio_outputs[:, :max(data['audio_lens']), :]
            if 'type' in data:
                mono_mask = torch.tensor([label == 'mono' for label in data['type']], dtype=torch.bool)
                cs_mask = torch.tensor([label == 'cs' for label in data['type']], dtype=torch.bool)
                del data['type']
            else:
                mono_mask = None
                cs_mask = None  
            if 'lang' in data:
                indices = [self.label_to_idx[label] for label in data['lang']]
                src_mask = torch.tensor([label == self.lang_dict['src_lang'] for label in data['lang']], dtype=torch.bool)
                tgt_mask = torch.tensor([label == self.lang_dict['tgt_lang'] for label in data['lang']], dtype=torch.bool)
                del data['lang']
                indices = torch.tensor(indices).unsqueeze(1) * self.group_size + torch.arange(self.group_size)
                lang_label = torch.zeros(indices.size(0), len(self.lang_dict) * self.group_size)
                lang_label.scatter_(1, indices, 1)
                original_shape = audio_outputs.shape[:-1]
                lang_label = lang_label.unsqueeze(dim=1).expand(-1, original_shape[1], -1)
                lang_label = lang_label.reshape(-1, lang_label.shape[-1])
            else:
                lang_label = None

            if self.is_moe_projector:
                attention_mask = torch.arange(data['audio_lens'].max()).to(data['audio_lens']).unsqueeze(0) < data['audio_lens'].unsqueeze(1)
                audio_tokens, balance_loss, lang_loss, _ = self.projector(audio_outputs, attention_mask, lang_label, self.group_size)
            else:
                B, _, _ = audio_outputs.shape
                src_audio_outputs = audio_outputs[src_mask]
                tgt_audio_outputs = audio_outputs[tgt_mask]
                src_audio_tokens = self.src_projector(src_audio_outputs)
                tgt_audio_tokens = self.tgt_projector(tgt_audio_outputs)
                _, L, H = src_audio_tokens.shape
                audio_tokens = torch.zeros((B, L, H)).to(src_audio_tokens)
                audio_tokens[src_mask] = src_audio_tokens
                audio_tokens[tgt_mask] = tgt_audio_tokens
                balance_loss = None
                lang_loss = None

            data['audio_tokens'] = audio_tokens
            if 'transcripts_ids' in data:
                del data['transcripts_ids']
            data = prepare_inputs_labels(llm=self.llm, **data)
        else:
            balance_loss = torch.tensor(0.0)
            lang_loss = torch.tensor(0.0)
        if mode == 'loss':
            return self.moe_compute_loss(data, balance_loss, lang_loss, data_samples, mono_mask, cs_mask, idx, max_idx)
        elif mode == 'predict':
            return self.predict(data, data_samples)
        elif mode == 'tensor':
            return self._forward(data, data_samples)
        else:
            raise NotImplementedError

    def _forward(self, data, data_samples=None):

        outputs = self.llm(**data)

        return outputs

    def predict(self, data, data_samples=None):
        outputs = self.llm(**data)
        logits_dict = [{'logits': logits} for logits in outputs.logits]
        return logits_dict

    def moe_compute_loss(self, data, balance_loss, lang_loss, data_samples=None, mono_mask=None, cs_mask=None, idx=None, max_idx=None):
        if self.use_transfer_loss and mono_mask is not None and cs_mask is not None and idx is not None and max_idx is not None:
            labels = data['labels']
            non_pad_num = (labels != -100).sum()
            del data['labels']
            outputs = self.llm(**data)
            logits = outputs.logits
            mask = mono_mask.unsqueeze(1).expand(-1, logits.shape[1]-1).to(logits.device)
            lambda_weight = 1 - (idx/max_idx)
            weight = torch.where(mask, torch.full_like(mask, lambda_weight, dtype=torch.float), torch.full_like(mask, 1-lambda_weight, dtype=torch.float)).contiguous().view(-1)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss(reduction='none')
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            ce_loss = loss_fct(shift_logits, shift_labels)
            ce_loss *= weight
            ce_loss = ce_loss.sum() / non_pad_num
        else:
            outputs = self.llm(**data)
            ce_loss = outputs.loss
        if self.is_moe_projector:
            loss_dict = {'loss': ce_loss + lang_loss + balance_loss,
                        'ce_loss': ce_loss, 'lang_loss': lang_loss, 'balance_loss': balance_loss}
        else:
            loss_dict = {'loss': ce_loss, 'ce_loss': ce_loss,}
        return loss_dict
    
    def compute_loss(self, data, data_samples=None):
        outputs = self.llm(**data)
        loss_dict = {'loss': outputs.loss}
        return loss_dict

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.llm, name)
