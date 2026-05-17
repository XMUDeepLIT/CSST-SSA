# Copyright (c) OpenMMLab. All rights reserved.
import torch
from mmengine.dataset import DefaultSampler
from mmengine.optim import AmpOptimWrapper, CosineAnnealingLR, LinearLR
from mmengine.hooks import (CheckpointHook, DistSamplerSeedHook, IterTimerHook,
                            LoggerHook, ParamSchedulerHook)

from torch.optim import AdamW
from peft import LoraConfig

from transformers import (AutoModelForCausalLM,
                          AutoTokenizer, BitsAndBytesConfig, WhisperModel)
from xtuner.dataset.map_fns import template_map_fn_factory
from xtuner.dataset.fisher import FisherDataset                                                                       
from xtuner.dataset.asr_transfer_st import ASRTransferSTDataset
from xtuner.dataset.collate_fns import st_audiomask_mel_collate_fn
from xtuner.utils import PROMPT_TEMPLATE
from xtuner.model import CSSTLLMModel
from xtuner.engine import CSSTLLMTestLoop
from xtuner.evaluation.metrics import SacreBLEUMetric
# from xtuner.evaluation.metrics import WERMetric

seed=0
#######################################################################
#                          PART 1  Settings                           #
#######################################################################

# Model
llm_name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
speech_encoder_name_or_path = 'openai/whisper-large-v3'
pretrained_pth = 'work_dirs/9b_llama3_chat_stage2_fisher/epoch_1.pth/mp_rank_00_model_states.pt'
# Data

root_dir = '{ENTER_ROOT_DIR_HERE}/' # Replace with the path to your Common Voice dataset root directory
src_lang = 'es'
tgt_lang = 'en'
src_wavs_path = root_dir + src_lang
tgt_wavs_path = root_dir + tgt_lang
fisher_root_dir = '{ENTER_ROOT_DIR_HERE}/' # Replace with the path to your Fisher dataset root directory
audio_folder='clips'
language = 'mono'
# debug=True
debug=False

prompt_template = PROMPT_TEMPLATE.llama3_chat
max_length = 2048

# Scheduler & Optimizer
batch_size = 8  # per_device
accumulative_counts = 4
dataloader_num_workers = 16
max_epochs = 1
optim_type = AdamW
lr = 2e-4
betas = (0.9, 0.999)
weight_decay = 0
max_norm = 1  # grad clip
warmup_ratio = 0.03

# Evaluation
evaluation_freq = 200
SYSTEM = ''


#######################################################################
#            PART 2  Model & Tokenizer & Speech Processor              #
#######################################################################
tokenizer = dict(
    type=AutoTokenizer.from_pretrained,
    pretrained_model_name_or_path=llm_name_or_path,
    trust_remote_code=True,
    padding_side='right',
)

model = dict(
    type=CSSTLLMModel,
    freeze_llm=True,
    freeze_speech_encoder=True,
    llm=dict(
        type=AutoModelForCausalLM.from_pretrained,
        pretrained_model_name_or_path=llm_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        ),
    llm_lora=dict(
        type=LoraConfig,
        r=256,
        lora_alpha=512,
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM'),
    speech_encoder=dict(
        type=WhisperModel.from_pretrained,
        pretrained_model_name_or_path=speech_encoder_name_or_path),
    pretrained_pth=pretrained_pth,
    speech_encoder_lora=dict(
        type=LoraConfig, r=64, lora_alpha=128, lora_dropout=0.05, bias='none'),
    lang_dict = {"src_lang": src_lang, "tgt_lang": tgt_lang},
    projector_depth=3,
    is_moe_projector=True,
    num_experts=14,
    num_selects=7
)


#######################################################################
#                      PART 3  Dataset & Dataloader                   #
#######################################################################


train_dataset = dict(
    type=ASRTransferSTDataset,
    src_wavs_path = src_wavs_path,
    src_lang = src_lang,
    tgt_wavs_path = tgt_wavs_path,
    tgt_lang = tgt_lang,
    data_path=fisher_root_dir,
    tokenizer=tokenizer,
    split='train',
    language=language,
    debug=debug,
    template_map_fn=dict(
        type=template_map_fn_factory, template=prompt_template),
    max_length=max_length,
    audio_folder=audio_folder,
    input_ids_with_output=True  # True for train
)

val_dataset = dict(
    type=FisherDataset,
    data_path=fisher_root_dir,
    tokenizer=tokenizer,
    split='eval',
    mode='s2t',
    language=language,
    debug=debug,
    template_map_fn=dict(
        type=template_map_fn_factory, template=prompt_template),
    max_length=max_length,
    audio_folder=audio_folder,
    input_ids_with_output=False  # False for test
)


test_dataset = dict(
    type=FisherDataset,
    data_path=fisher_root_dir,
    tokenizer=tokenizer,
    split='test',
    mode='s2t',
    language=language,
    debug=debug,
    template_map_fn=dict(
        type=template_map_fn_factory, template=prompt_template),
    max_length=max_length,
    audio_folder=audio_folder,
    input_ids_with_output=False  # False for test
)


train_dataloader = dict(
    batch_size=batch_size,
    num_workers=dataloader_num_workers,
    dataset=train_dataset,
    sampler=dict(
        type=DefaultSampler,
        shuffle=True),
    collate_fn=dict(
        type=st_audiomask_mel_collate_fn
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    dataset=val_dataset,
    sampler=dict(
        type=DefaultSampler,
        shuffle=False),
    collate_fn=dict(type=st_audiomask_mel_collate_fn)
)


test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    dataset=test_dataset,
    sampler=dict(
        type=DefaultSampler,
        shuffle=False),
    collate_fn=dict(type=st_audiomask_mel_collate_fn)
)

val_evaluator = dict(
    type=SacreBLEUMetric,
    tokenizer=tokenizer,
    prefix='sacrebleu_test',
    dump_dir='work_dirs/9b_llama3',
    epoch_num='val_s3_fisher'
)

test_evaluator = dict(
    type=SacreBLEUMetric,
    tokenizer=tokenizer,
    prefix='sacrebleu_test',
    dump_dir='work_dirs/9b_llama3',
    epoch_num='test_s3_fisher'
)


#######################################################################
#                    PART 4  Scheduler & Optimizer                    #
#######################################################################
# optimizer
optim_wrapper = dict(
    type=AmpOptimWrapper,
    optimizer=dict(
        type=optim_type, lr=lr, betas=betas, weight_decay=weight_decay),
    clip_grad=dict(max_norm=max_norm, error_if_nonfinite=False),
    accumulative_counts=accumulative_counts,
    loss_scale='dynamic',
    dtype='float16')


# learning policy
# More information: https://github.com/open-mmlab/mmengine/blob/main/docs/en/tutorials/param_scheduler.md  # noqa: E501
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1e-5,
        by_epoch=True,
        begin=0,
        end=warmup_ratio * max_epochs,
        convert_to_iter_based=True),
    dict(
        type=CosineAnnealingLR,
        eta_min=0.0,
        by_epoch=True,
        begin=warmup_ratio * max_epochs,
        T_max=max_epochs,
        convert_to_iter_based=True)
]


# train, val, test setting
train_cfg = dict(by_epoch=True, max_epochs=max_epochs, val_interval=1)
val_cfg = dict(
    type=CSSTLLMTestLoop,
    tokenizer=tokenizer,
    system=SYSTEM,
    num_beams=5,
    do_sample=False,
    # fp16=True,
    prompt_template=prompt_template,
    max_new_tokens=256)
test_cfg = dict(
    type=CSSTLLMTestLoop,
    tokenizer=tokenizer,
    system=SYSTEM,
    num_beams=5,
    do_sample=False,
    # fp16=True,
    prompt_template=prompt_template,
    max_new_tokens=256)


#######################################################################
#                           PART 5  Runtime                           #
#######################################################################
# Log the dialogue periodically during the training process, optional

# configure default hooks
default_hooks = dict(
    # record the time of every iteration.
    timer=dict(type=IterTimerHook),
    # print log every 100 iterations.
    logger=dict(type=LoggerHook, interval=10),
    # enable the parameter scheduler.
    param_scheduler=dict(type=ParamSchedulerHook),
    # save checkpoint per epoch.
    checkpoint=dict(type=CheckpointHook, interval=1),
    # set sampler seed in distributed evrionment.
    sampler_seed=dict(type=DistSamplerSeedHook),
)

# configure environment
env_cfg = dict(
    # whether to enable cudnn benchmark
    cudnn_benchmark=False,
    # set multi process parameters
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    # set distributed parameters
    dist_cfg=dict(backend='nccl'),
)

# set visualizer
visualizer = None

# set log level
log_level = 'INFO'

# load from which checkpoint
load_from = None

# whether to resume training from the loaded checkpoint
resume = False

# Defaults to use random seed and disable `deterministic`
randomness = dict(seed=seed, deterministic=False)