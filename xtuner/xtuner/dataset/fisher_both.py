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
    data_path,
    mode='s2t',
    tgt_lang='English',
    split='train',
    audio_folder='',
    language='cs',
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

    wavs_path = os.path.join(data_path, split, language, audio_folder)
    wavs_names = os.listdir(wavs_path)
    wavs_names = sorted([f for f in wavs_names if os.path.isfile(os.path.join(wavs_path, f))])

    src_file = os.path.join(data_path, split, language, "fisher.transcript")
    tgt_file = os.path.join(data_path, split, language, "fisher.translation")
    src_texts = []
    tgt_texts = []
    with open(src_file, 'r') as f:
        for line in f:
            src_texts.append(line.strip())
    with open(tgt_file, 'r') as f:
        for line in f:
            tgt_texts.append(line.strip())

    raw_data = zip(wavs_names, src_texts, tgt_texts)

    output_list = []
    for wav_name, src_text, tgt_text  in raw_data:
        if mode == 's2t':
            conv = {
                'input':
                '<audio>\nPlease translate the audio into {} sentence.'.format(tgt_lang),
                'output':
                tgt_text
            }
            item_processed = dict(
                conversation=[conv],
                tgt_lang_text=tgt_text,
                src_lang_text=src_text,
                ids=wav_name,
                type=language,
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
                ids=wav_name,
                type=language,
            )
        output_list.append(item_processed)

    return output_list


class FisherBothDataset(Dataset):
    def __init__(self,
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
                 mode='s2t',
                 ):

        super().__init__()

        assert data_path and tokenizer
        self.audio_folder = audio_folder
        self.data_path = data_path
        self.split = split
        self.mode = mode

        raw_data = self.get_data_ids(
            data_path=data_path,
            split=split,
            mode=mode,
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
            with_transcripts=True,
            map_num_proc=2)

    def get_data_ids(self, data_path, split, mode,
                     audio_folder):
        raw_data = []
        print_log('*' * 30, logger='current')
        print_log(f'split is {split}, data mode is {mode}',
            logger='current')
        if mode == 's2t':
            for language in ['cs', 'mono']:
                s2t_raw_data = convert_data(
                    data_path,
                    tgt_lang='English',
                    mode='s2t',
                    split=split,
                    audio_folder=audio_folder,
                    language=language
                )
                raw_data += s2t_raw_data
        elif mode == 'asr':
            for language in ['cs', 'mono']:
                asr_raw_data = convert_data(
                    data_path,
                    mode='asr',
                    split=split,
                    audio_folder=audio_folder,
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

        wav_path = os.path.join(self.data_path, self.split, 'both', self.audio_folder, data_dict['ids'])
        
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
        return data_dict
