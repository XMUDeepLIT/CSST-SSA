import csv
import logging
import os
from typing import List, Optional
import re
import torch
import whisper
import numpy as np
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_from_disk
from mmengine import print_log
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import PreTrainedModel
from datasets import load_dataset

from xtuner.dataset.huggingface import process_hf_dataset
from xtuner.utils import IGNORE_INDEX, AUDIO_TOKEN_INDEX

device = 'cuda' if torch.cuda.device_count() > 0 else 'cpu'

def has_letters(s):
    return bool(re.search('[a-zA-Z]', s))

def convert_data(
    dataset,
    mode='s2t',
    tgt_lang='English',
    lang='mono'
):
    """
    Args:
        mode (str):
            's2t': speech-to-text translation
            'asr': speech-to-text recognition
        tgt_lang (str):

    Return:
        output_list (List)
    """


    src_texts = dataset['transcription']
    tgt_texts = dataset['translation']
    audios = dataset['audio']
    raw_data = zip(src_texts, tgt_texts, audios)

    output_list = []
    for src_text, tgt_txt, audio in raw_data:
        if lang == 'mono' and has_letters(src_text):
            continue
        if lang == 'cs' and not has_letters(src_text):
            continue
        if mode == 's2t':
            conv = {
                'input':
                '<audio>\nPlease translate the audio into {} sentence.'.format(tgt_lang),
                'output':
                tgt_txt
            }
            item_processed = dict(
                conversation=[conv],
                tgt_lang_text=tgt_txt,
                src_lang_text=src_text,
                audio=audio
            )
        elif mode == 'asr':
            conv = {
                'input':
                '<audio>\nPlease transcribe the audio into corresponding sentence.',
                'output':
                src_text
            }
            item_processed = dict(
                conversation=[conv],
                tgt_lang_text=src_text,
                src_lang_text=src_text,
                audio=audio
            )
            
        output_list.append(item_processed)

    return output_list


class NTUMLDataset(Dataset):
    def __init__(self,
                 data_path,
                 tokenizer,
                 language,
                 max_dataset_length=None,
                 dataset_map_fn=None,
                 template_map_fn=None,
                 max_length=2048,
                 input_ids_with_output=True,
                 debug=False,
                 split='train',
                 mode='s2t'
                 ):

        super().__init__()
        print_log('*' * 30, logger='current')
        print_log(f'split is {split}, data mode is {mode}',
            logger='current')
        self.split = split
        self.language = language
        print_log("load_dataset", logger='current')
        self.dataset = load_dataset(data_path)[split]
        print_log("get_data_ids", logger='current')
        raw_data = self.get_data_ids(
            dataset=self.dataset,
            mode=mode,
            language=language
            )
        if debug:
            debug_length = int(len(raw_data) * 0.01)
            raw_data= raw_data[:debug_length]
        raw_data = DatasetDict({split: HFDataset.from_list(raw_data)})
        print_log("process_hf_dataset", logger='current')
        self.text_data = process_hf_dataset(
            # TODO: need to merge latest xtuner
            # broadcast_from_master=False,
            dataset=raw_data,
            tokenizer=tokenizer,
            max_length=max_length,
            dataset_map_fn=dataset_map_fn,
            template_map_fn=template_map_fn,
            split=split,
            max_dataset_length=max_dataset_length,
            remove_unused_columns=False,
            pack_to_max_length=False,
            with_audio_token=True,
            input_ids_with_output=input_ids_with_output,
            with_transcripts=True,
            map_num_proc=8)
        print_log("dataset_init_end", logger='current')

    def get_data_ids(self, dataset, mode, language):
        raw_data = []
        if mode == 's2t':
            if language == 'both':
                s2t_raw_data = convert_data(
                    dataset,
                    tgt_lang='English',
                    mode='s2t',
                    lang='mono'
                )
                raw_data += s2t_raw_data
                s2t_raw_data_cs = convert_data(
                    dataset,
                    tgt_lang='English',
                    mode='s2t',
                    lang='cs'
                )
                raw_data += s2t_raw_data_cs
            else:
                s2t_raw_data = convert_data(
                    dataset,
                    tgt_lang='English',
                    mode='s2t',
                    lang=language
                )
                raw_data += s2t_raw_data
        elif mode == 'asr':
            asr_raw_data = convert_data(
                dataset,
                mode='asr',
                lang=language
            )
            raw_data += asr_raw_data
        else:
            raise NotImplementedError("Dataset Mode Only Support s2t and asr")
        return raw_data


    @property
    def modality_length(self):
        length_list = []
        for data_dict in self.text_data:
            cur_len = len(data_dict['input_ids'])
            if data_dict.get('audio', None) is None:
                cur_len = -cur_len
            length_list.append(cur_len)
        return length_list

    def __len__(self):
        return len(self.text_data)

    def __getitem__(self, index):
        data_dict = self.text_data[index]
        audio = torch.from_numpy(np.array(data_dict['audio']['array'])).float()
        audio_len = audio.shape[0]
        audio = whisper.pad_or_trim(audio)
        max_audio_len = audio.shape[0]

        # (128, 3000)
        with torch.no_grad():
            mel = whisper.log_mel_spectrogram(audio, n_mels = 128)

        max_mel_len = mel.shape[1]
        mel_features_len = int(audio_len / max_audio_len * max_mel_len)
        features_len = mel_features_len // 2
        data_dict['audio_tokens'] = mel
        data_dict['audio_lens'] = features_len
        return data_dict
