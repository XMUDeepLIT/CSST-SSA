import csv
import logging
import os
import re
from typing import List, Optional
import numpy as np
import torch
import whisper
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
lang2word = {
    "en": "English",
    "es": "Spanish",
    "zh-CN": "Chinese"
}
def has_letters(s):
    return bool(re.search('[a-zA-Z]', s))

def covost_convert_data(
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
            audio=None,
            lang=src_lang,
            name='covost',
            type='mono'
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
            audio=None,
            lang=tgt_lang,
            name='covost',
            type='mono'
        )
        output_list.append(item_processed)

    return output_list

def ml_convert_data(
    dataset,
    mode='s2t',
    src_lang='zh-CN',
    tgt_lang='en',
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
        ids_list (List)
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
                '<audio>\nPlease translate the audio into {} sentence.'.format(lang2word[tgt_lang]),
                'output':
                tgt_txt
            }
            item_processed = dict(
                conversation=[conv],
                tgt_lang_text=tgt_txt,
                ids=None,
                lang=src_lang,
                audio=audio,
                name='ntuml',
                type='mono'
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
                ids=None,
                lang=src_lang,
                audio=audio,
                name='ntuml',
                type='mono'
            )
        output_list.append(item_processed)

    return output_list


class ASRTransferSTMLDataset(Dataset):
    def __init__(self,
                 src_wavs_path,
                 src_lang,
                 tgt_wavs_path,
                 tgt_lang,
                 data_path,
                 tokenizer,
                 max_dataset_length=None,
                 dataset_map_fn=None,
                 template_map_fn=None,
                 max_length=2048,
                 input_ids_with_output=True,
                 audio_folder='clips',
                 debug=False,
                 split='train',
                 language='mono'
                 ):

        super().__init__()
        self.src_wavs_path = src_wavs_path
        self.src_lang = src_lang
        self.tgt_wavs_path = tgt_wavs_path
        self.tgt_lang = tgt_lang
        assert data_path and tokenizer
        self.audio_folder = audio_folder
        self.data_path = data_path
        self.split = split
        self.language = language
        self.dataset = load_dataset(data_path)[split]
        raw_data = self.get_data_ids(
            src_wavs_path = self.src_wavs_path,
            src_lang = self.src_lang,
            tgt_wavs_path= self.tgt_wavs_path,
            tgt_lang= self.tgt_lang,
            dataset=self.dataset,
            split=split,
            audio_folder=audio_folder
            )
        if debug:
            debug_length = int(len(raw_data) * 0.01)
            raw_data= raw_data[:debug_length]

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

    def get_data_ids(self, src_wavs_path, src_lang, tgt_wavs_path, tgt_lang, dataset, split,
                     audio_folder):
        raw_data = []
        print_log('*' * 30, logger='current')
        print_log(f'split is {split}',
            logger='current')
        src_dict = {}
        tgt_dict = {}
        with open(os.path.join(src_wavs_path, 'validated_' + split + '.tsv'), newline='', encoding='utf-8') as tsvfile:
            reader = csv.reader(tsvfile, delimiter='\t')
            # skip head
            next(reader)
            for row in reader:
                if row[1] in src_dict:
                    assert src_dict[row[1]] == row[2]
                    continue
                src_dict[row[1]] = row[2]
        with open(os.path.join(tgt_wavs_path, 'validated_' + split + '.tsv'), newline='', encoding='utf-8') as tsvfile:
            reader = csv.reader(tsvfile, delimiter='\t')
            next(reader)
            for row in reader:
                if row[1] in tgt_dict:
                    assert tgt_dict[row[1]] == row[2]
                    continue
                tgt_dict[row[1]] = row[2]
        asr_raw_data = covost_convert_data(src_dict, src_lang, tgt_dict, tgt_lang)
        s2t_raw_data = ml_convert_data(dataset, mode='s2t', src_lang=src_lang, tgt_lang=tgt_lang, lang=self.language)
        raw_data += asr_raw_data
        raw_data += s2t_raw_data
    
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
        if data_dict['name'] == 'ntuml':
            audio = torch.from_numpy(np.array(data_dict['audio']['array'])).float()
        elif data_dict['name'] == 'covost':
            if data_dict['lang'] == self.src_lang:
                wav_path = os.path.join(self.src_wavs_path, self.audio_folder, data_dict['ids'])
            elif data_dict['lang'] == self.tgt_lang:
                wav_path = os.path.join(self.tgt_wavs_path, self.audio_folder, data_dict['ids'])
            audio = whisper.load_audio(str(wav_path))
            audio = torch.from_numpy(audio)
        else:
            raise NotImplementedError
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