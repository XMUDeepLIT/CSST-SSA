# Copyright (c) OpenMMLab. All rights reserved.
import csv
import logging
import os
from typing import List, Optional

import torch
import whisper
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_from_disk
from mmengine import print_log
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import PreTrainedModel
from xtuner.dataset.huggingface import process_hf_dataset
from xtuner.utils import IGNORE_INDEX, AUDIO_TOKEN_INDEX


device = 'cuda' if torch.cuda.device_count() > 0 else 'cpu'

def convert_data(
    src_dict,
    src_lang,
    tgt_dict,
    tgt_lang,
):

    output_list = []

    for wav_name, text in src_dict.items():
        conv = {
            'input':
            '<audio>\nPlease transcribe the audio into corresponding sentence.',
            'output':
            text
        }
        item_processed = dict(
            conversation=[conv],
            tgt_lang_text=text,
            ids=wav_name,
            lang=src_lang,
        )
        output_list.append(item_processed)


    for wav_name, text in tgt_dict.items():
        conv = {
            'input':
            '<audio>\nPlease transcribe the audio into corresponding sentence.',
            'output':
            text
        }
        item_processed = dict(
            conversation=[conv],
            tgt_lang_text=text,
            ids=wav_name,
            lang=tgt_lang,
        )
        output_list.append(item_processed)

    return output_list


class MonoASRDataset(Dataset):
    def __init__(self,
                 src_wavs_path,
                 src_lang,
                 tgt_wavs_path,
                 tgt_lang,
                 tokenizer,
                 debug=False,
                 split='train',
                 audio_folder = 'clips',
                 max_dataset_length=None,
                 dataset_map_fn=None,
                 template_map_fn=None,
                 max_length=2048,
                 input_ids_with_output=True):
        super().__init__()

        assert src_wavs_path and tgt_wavs_path
        self.split = split
        self.src_wavs_path = src_wavs_path
        self.src_lang = src_lang
        self.tgt_wavs_path = tgt_wavs_path
        self.tgt_lang = tgt_lang
        self.audio_folder = audio_folder
        self.debug=debug

        raw_data = self.get_data_ids(
            src_wavs_path = self.src_wavs_path,
            src_lang = self.src_lang,
            tgt_wavs_path= self.tgt_wavs_path,
            tgt_lang= self.tgt_lang,
            split = self.split
        )
        if debug:
            debug_length = int(len(raw_data) * 0.01)
            raw_data = raw_data[:debug_length]

        raw_data = DatasetDict({split: HFDataset.from_list(raw_data)})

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
            with_transcripts=True)


    def get_data_ids(self, src_wavs_path, src_lang, tgt_wavs_path, tgt_lang, split):

        src_dict = {}
        tgt_dict = {}
        with open(os.path.join(src_wavs_path, split + '.tsv'), newline='', encoding='utf-8') as tsvfile:
            reader = csv.reader(tsvfile, delimiter='\t')
            # skip head
            header = next(reader)
            try:
                path_col_index = header.index("path")
            except ValueError:
                raise ValueError(f"No path column exists")
            try:
                sentence_col_index = header.index("sentence")
            except ValueError:
                raise ValueError(f"No sentence column exists")
            for row in reader:
                if len(row[sentence_col_index]) == 0:
                    continue
                if row[path_col_index] in src_dict:
                    assert src_dict[row[path_col_index]] == row[sentence_col_index]
                    continue
                src_dict[row[path_col_index]] = row[sentence_col_index]
        with open(os.path.join(tgt_wavs_path, split + '.tsv'), newline='', encoding='utf-8') as tsvfile:
            reader = csv.reader(tsvfile, delimiter='\t')
            header = next(reader)
            try:
                path_col_index = header.index("path")
            except ValueError:
                raise ValueError(f"No path column exists")
            try:
                sentence_col_index = header.index("sentence")
            except ValueError:
                raise ValueError(f"No sentence column exists")
            for row in reader:
                if len(row[sentence_col_index]) == 0:
                    continue
                if row[path_col_index] in tgt_dict:
                    assert tgt_dict[row[path_col_index]] == row[sentence_col_index]
                    continue
                tgt_dict[row[path_col_index]] = row[sentence_col_index]
        raw_data = convert_data(src_dict, src_lang, tgt_dict, tgt_lang)
        return raw_data


    def __len__(self):
        return len(self.text_data)

    def __getitem__(self, index):
        data_dict = self.text_data[index]
        if data_dict['lang'] == self.src_lang:
            wav_path = os.path.join(self.src_wavs_path, self.audio_folder, data_dict['ids'])
        elif data_dict['lang'] == self.tgt_lang:
            wav_path = os.path.join(self.tgt_wavs_path, self.audio_folder, data_dict['ids'])
        else:
            raise NotImplementedError
        audio = whisper.load_audio(str(wav_path))
        audio = torch.from_numpy(audio)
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
        data_dict['input_ids'] = self.text_data[index]['input_ids']
        data_dict['labels'] = self.text_data[index]['labels']
        return data_dict