#!/bin/bash

source deactivate
source activate vs_flux

rm -r /home/jovyan/.cache/huggingface/accelerate/default_config.yaml
accelerate config default

accelerate launch /home/jovyan/sobolev/vs/fun_seminar/train_dreambooth_lora_flux.py \
  --pretrained_model_name_or_path="/home/jovyan/sobolev/vs/stable-diffusion/FLUX.1-dev"  \
  --instance_data_dir="/home/jovyan/sobolev/vs/datasets/andrey" \
  --output_dir="/home/jovyan/sobolev/vs/andrey_results/" \
  --mixed_precision="bf16" \
  --instance_prompt="A man standing with his arms crossed over his chest. He is wearing a plain red t-shirt and black glasses. The background is a clean, solid white, emphasizing the subject in the foreground." \
  --resolution=1024 \
  --train_batch_size=1 \
  --guidance_scale=1 \
  --gradient_accumulation_steps=4 \
  --optimizer="prodigy" \
  --learning_rate=1. \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=1500 \
  --checkpointing_steps=100 \
  --seed="0" \
  --rank=16 \
