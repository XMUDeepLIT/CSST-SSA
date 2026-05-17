# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Sequence

import torch
from mmengine.evaluator import Evaluator
from mmengine.model import is_model_wrapper
from mmengine.registry import LOOPS
from mmengine.runner import TestLoop, autocast
from mmengine.utils.misc import get_object_from_string
from torch.utils.data import DataLoader
from transformers import GenerationConfig, StoppingCriteriaList

from xtuner.model.csstllm import prepare_inputs_labels
from xtuner.registry import BUILDER
from xtuner.utils import StopWordStoppingCriteria

from xtuner.model.csstllm import AudioEncoder, MoEAudioEncoder


def get_stop_criteria(
    tokenizer,
    stop_words=[],
):
    stop_criteria = StoppingCriteriaList()
    for word in stop_words:
        stop_criteria.append(StopWordStoppingCriteria(tokenizer, word))
    return stop_criteria


@LOOPS.register_module()
class CSSTLLMTestLoop(TestLoop):

    def __init__(self,
                 runner,
                 tokenizer,
                 dataloader: DataLoader | Dict,
                 evaluator: Evaluator | Dict | List,
                 fp16: bool = False,
                 system='',
                 prompt_template=None,
                 max_new_tokens=256,
                 num_beams=1,
                 do_sample=True,
                 stop_word=None,
                 end_str=None):
        super().__init__(runner, dataloader, evaluator, fp16)
        if prompt_template is None:
            instruction = '{input}'
        else:
            if isinstance(prompt_template, str):  # for resume
                prompt_template = get_object_from_string(prompt_template)
            instruction = prompt_template.get('INSTRUCTION', '{input}')
            if system != '':
                system = prompt_template.get(
                    'SYSTEM', '{system}\n').format(system=system)
        self.instruction = instruction
        self.system = system
        self.max_new_tokens = max_new_tokens
        self.tokenizer = BUILDER.build(tokenizer)
        # default generation config
        self.gen_config = GenerationConfig(
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.1,
            top_p=0.75,
            top_k=40,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None else
            self.tokenizer.eos_token_id,
        )
        if stop_word is not None:
            self.stop_criteria = get_stop_criteria(
                tokenizer=self.tokenizer, stop_words=stop_word)
        else:
            self.stop_criteria = StoppingCriteriaList()
        self.end_str = end_str

    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """Iterate one mini-batch.

        Args:
            data_batch (Sequence[dict]): Batch of data from dataloader.
        """
        self.runner.call_hook(
            'before_test_iter', batch_idx=idx, data_batch=data_batch)
        # predictions should be sequence of BaseDataElement
        if self.fp16:
            if is_model_wrapper(self.runner.model):
                self.runner.model.module = self.runner.model.module.to(
                    torch.float16)
            else:
                self.runner.model = self.runner.model.to(torch.float16)

        with autocast(enabled=self.fp16, dtype=torch.float16):
            if is_model_wrapper(self.runner.model):
                data_preprocessor = self.runner.model.module.data_preprocessor  # noqa: E501
                audio_data_dtype = self.runner.model.module.speech_encoder.conv1.weight.dtype  # noqa: E501
                if self.runner.model.module.is_moe_projector:
                    llm_data_dtype = self.runner.model.module.projector.layers[0].calculator.experts.linears[0].dtype
                    projector = self.runner.model.module.projector
                    is_moe_projector = True
                else:
                    llm_data_dtype = self.runner.model.module.src_projector.model[0].weight.dtype
                    src_projector = self.runner.model.module.src_projector
                    tgt_projector = self.runner.model.module.tgt_projector
                    is_moe_projector = False
                # if isinstance(self.runner.model.projector, AudioEncoder):
                #     llm_data_dtype = self.runner.model.module.projector.model[0].weight.dtype
                # elif isinstance(self.runner.model.projector, MoEAudioEncoder):
                #     llm_data_dtype = self.runner.model.module.projector.layers[0].calculator.experts.linears[0].dtype
                speech_encoder = self.runner.model.module.speech_encoder
                llm = self.runner.model.module.llm
                generate_fn = self.runner.model.module.generate
                decoder_start_token_id = self.runner.model.module.speech_encoder.config.decoder_start_token_id  # noqa: E501
                label_to_idx = self.runner.model.module.label_to_idx
                group_size = self.runner.model.module.group_size
                lang_dict = self.runner.model.module.lang_dict
            else:
                data_preprocessor = self.runner.model.data_preprocessor
                audio_data_dtype = self.runner.model.speech_encoder.conv1.weight.dtype  # noqa: E501
                if self.runner.model.is_moe_projector:
                    llm_data_dtype = self.runner.model.projector.layers[0].calculator.experts.linears[0].dtype
                    projector = self.runner.model.projector
                    is_moe_projector = True
                else:
                    llm_data_dtype = self.runner.model.src_projector.model[0].weight.dtype
                    src_projector = self.runner.model.src_projector
                    tgt_projector = self.runner.model.tgt_projector
                    is_moe_projector = False
                # if isinstance(self.runner.model.projector, AudioEncoder):
                #     llm_data_dtype = self.runner.model.projector.model[0].weight.dtype
                # elif isinstance(self.runner.model.projector, MoEAudioEncoder):
                #     llm_data_dtype = self.runner.model.projector.layers[0].calculator.experts.linears[0].dtype
                speech_encoder = self.runner.model.speech_encoder
                llm = self.runner.model.llm
                generate_fn = self.runner.model.generate
                decoder_start_token_id = self.runner.model.speech_encoder.config.decoder_start_token_id  # noqa: E501
                label_to_idx = self.runner.model.label_to_idx
                group_size = self.runner.model.group_size
                lang_dict = self.runner.model.lang_dict

            data_batch = data_preprocessor(data_batch, False)

            data = data_batch['data']
                                
            data['audio_tokens'] = data['audio_tokens'].to(audio_data_dtype)
            batch_size = data['audio_tokens'].shape[0]
            decoder_input_ids = torch.tensor([[1] * batch_size
                                              ]) * decoder_start_token_id
            # audio_outputs = speech_encoder(
            #     data['audio_tokens'],
            #     decoder_input_ids=decoder_input_ids.to(
            #         data['audio_tokens'].device),
            #     output_hidden_states=True).encoder_last_hidden_state
            # for name, param in self.runner.model.named_parameters():
            #     print(f"{name}" + f":{param.data}\n")
            
            audio_outputs = speech_encoder(
                data['audio_tokens'],
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,).last_hidden_state
            audio_outputs = audio_outputs.to(llm_data_dtype)
            data['audio_lens'] = torch.where(audio_outputs.shape[1]<=data['audio_lens'], audio_outputs.shape[1], data['audio_lens'])
            audio_outputs = audio_outputs[:, :max(data['audio_lens']), :]
            lang_label = None
            if 'lang' in data:
                indices = [label_to_idx[label] for label in data['lang']]
                src_mask = torch.tensor([label == lang_dict['src_lang'] for label in data['lang']], dtype=torch.bool)
                tgt_mask = torch.tensor([label == lang_dict['tgt_lang'] for label in data['lang']], dtype=torch.bool)
                del data['lang']
                indices = torch.tensor(indices).unsqueeze(1) * group_size + torch.arange(group_size)
                lang_label = torch.zeros(indices.size(0), len(lang_dict) * group_size)
                lang_label.scatter_(1, indices, 1)
                original_shape = audio_outputs.shape[:-1]
                lang_label = lang_label.unsqueeze(dim=1).expand(-1, original_shape[1], -1)
                lang_label = lang_label.reshape(-1, lang_label.shape[-1])
            if is_moe_projector:
                if lang_label is None:
                    audio_tokens, _, _, _ = projector(audio_outputs)
                else:
                    attention_mask = torch.arange(data['audio_lens'].max()).to(data['audio_lens']).unsqueeze(0) < data['audio_lens'].unsqueeze(1)
                    audio_tokens, _, _, _ = projector(audio_outputs, attention_mask, lang_label, group_size)

            else:
                B, _, _ = audio_outputs.shape
                src_audio_outputs = audio_outputs[src_mask]
                tgt_audio_outputs = audio_outputs[tgt_mask]
                src_audio_tokens = src_projector(src_audio_outputs)
                tgt_audio_tokens = tgt_projector(tgt_audio_outputs)
                _, L, H = src_audio_tokens.shape
                audio_tokens = torch.zeros((B, L, H)).to(src_audio_tokens)
                audio_tokens[src_mask] = src_audio_tokens
                audio_tokens[tgt_mask] = tgt_audio_tokens
            
            # padding_mask = torch.arange(max(data['audio_lens'])).expand(len(audio_outputs), max(data['audio_lens'])).to(data['audio_lens'])
            # data['encoder_attention_mask'] = padding_mask < data['audio_lens'].unsqueeze(dim=-1)
            mm_inputs = prepare_inputs_labels(
                llm=llm,
                input_ids=data['input_ids'],
                audio_lens=data['audio_lens'],
                audio_tokens=audio_tokens)
            mm_inputs['inputs_embeds'] = mm_inputs['inputs_embeds'].to(
                llm_data_dtype)
            # data = {
            #     'input_ids': None,
            #     'position_ids': None,
            #     'attention_mask': None,
            #     'past_key_values': None,
            #     'inputs_embeds': llm.get_input_embeddings()(data['input_ids']),
            #     'encoder_hidden_states': audio_tokens,
            #     'labels': None,
            # }
            generation_output = generate_fn(
                **mm_inputs,
                max_new_tokens=self.max_new_tokens,
                generation_config=self.gen_config,
                bos_token_id=self.tokenizer.bos_token_id,
                stopping_criteria=self.stop_criteria)

            generations = self.tokenizer.batch_decode(
                generation_output, skip_special_tokens=True)

            if self.end_str:
                generations = [
                    item.split(self.end_str)[0] for item in generations
                ]

        self.evaluator.process(data_samples=generations, data_batch=data_batch)
        self.runner.call_hook(
            'after_test_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=generations)
