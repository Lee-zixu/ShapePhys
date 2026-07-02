"""Unified ShapePhys training entry point.

Examples:
    python train.py --task oacir --dataset Fashion --data-root ./Datasets/OACIRR
    python train.py --task mcir --dataset mcirr --mcirr_path ./Datasets/CIRR
"""

from __future__ import annotations


import argparse
import logging
import os
import sys
import warnings
import json
import torch
import random
import numpy as np
import pandas as pd
import utils
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import List
from tqdm import tqdm
from torch import optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import OneCycleLR
from lavis.models import load_model_and_preprocess
from statistics import mean, geometric_mean, harmonic_mean

from data_utils import (
    squarepad_transform, targetpad_transform,
    OACIRRDataset, CIRRDataset, FashionIQDataset
)
from utils import (
    custom_collate_fn, collate_fn, update_train_running_results_dict,
    set_train_bar_description_dict, extract_index_blip_features,
    save_model, generate_randomized_fiq_caption, device
)
from evaluate import (
    compute_oacirr_val_metrics, compute_oacirr_bounding_box_val_metrics,
    compute_cirr_val_metrics, compute_fiq_val_metrics
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")


def finetune_oacirr(train_variant: str, num_epochs: int, blip_model_name: str, blip_model_weight: str,
                    vit_backbone: str, learning_rate: float, batch_size: int, validation_frequency: int,
                    transform: str, save_training: bool, save_best: bool, save_memory: bool, **kwargs):
    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    training_path = Path(kwargs['save_dir']) / f"OACIR_{train_variant}_finetune_{blip_model_name}_{training_start}"
    training_path.mkdir(exist_ok=False, parents=True)

    with open(training_path / "training_hyperparameters.json", 'w+') as file:
        json.dump(training_hyper_params, file, sort_keys=True, indent=4)

    blip_model, _, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=vit_backbone, is_eval=False, device=device)

    if blip_model_weight:
        blip_model_checkpoint = torch.load(blip_model_weight, map_location=device)
        msg = blip_model.load_state_dict(blip_model_checkpoint[blip_model.__class__.__name__], strict=False)
        print(f"Missing keys when loading weights: {msg.missing_keys}")

    input_dim = 224

    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        preprocess = targetpad_transform(kwargs['target_ratio'], input_dim)
        print(f"Target pad with target_ratio={kwargs['target_ratio']} preprocess pipeline is used")
    else:
        raise ValueError("Image preprocess transform should be in ['squarepad', 'targetpad']")

    data_root = kwargs['data_root']

    is_visual_baseline = (kwargs.get('bounding_box_width', 0) > 0) or kwargs.get('bounding_box_crop', False)
    actual_highlight_training = False if is_visual_baseline else kwargs.get('highlight_training', False)

    relative_train_dataset = OACIRRDataset(
        data_root=data_root, variant=train_variant, split='train', mode='relative', preprocess=preprocess,
        highlight_training=actual_highlight_training, text_entity=kwargs['text_entity'],
        bounding_box_width=kwargs['bounding_box_width'], bounding_box_color=kwargs['bounding_box_color'],
        bounding_box_crop=kwargs.get('bounding_box_crop', False),
        noise_ratio=kwargs.get('noise_ratio', 0.0)
    )
    relative_train_loader = DataLoader(
        dataset=relative_train_dataset, batch_size=batch_size, num_workers=kwargs['num_workers'],
        pin_memory=False, collate_fn=custom_collate_fn, drop_last=True, shuffle=True
    )
    val_variants = ['Fashion', 'Car', 'Product', 'Landmark'] if train_variant == 'Union' else [train_variant]
    val_datasets = {}
    validation_log_frame = {}

    for variant in val_variants:
        relative_val_dataset = OACIRRDataset(data_root, variant, 'val', 'relative', preprocess, highlight_inference=kwargs['highlight_inference'], text_entity=kwargs['text_entity'])
        classic_val_dataset = OACIRRDataset(data_root, variant, 'val', 'classic', preprocess)

        classic_val_dataset_bounding_box = None
        if kwargs['bounding_box_width'] or kwargs['bounding_box_crop']:
            classic_val_dataset_bounding_box = OACIRRDataset(
                data_root, variant, 'val', 'classic', preprocess,
                bounding_box_width=kwargs['bounding_box_width'], bounding_box_color=kwargs['bounding_box_color'], bounding_box_crop=kwargs['bounding_box_crop']
            )
        val_datasets[variant] = (relative_val_dataset, classic_val_dataset, classic_val_dataset_bounding_box)
        validation_log_frame[variant] = pd.DataFrame()

    optimizer = optim.AdamW([{'params': filter(lambda p: p.requires_grad, blip_model.parameters()), 'lr': learning_rate, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay': 0.05}])
    scheduler_pct_start = min(1.5 / num_epochs, 0.95)
    scheduler = OneCycleLR(optimizer, max_lr=learning_rate, pct_start=scheduler_pct_start, div_factor=100., steps_per_epoch=len(relative_train_loader), epochs=num_epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_arithmetic = 0
    training_log_frame = pd.DataFrame()

    print(f'===== Training loop started =====')
    for epoch in range(num_epochs):
        train_running_results = {'images_in_epoch': 0}
        train_bar = tqdm(relative_train_loader, dynamic_ncols=True, ascii=True, mininterval=10.0)

        for idx, batch_data in enumerate(train_bar):
            reference_images = batch_data[0].to(device, non_blocking=True)
            target_images = batch_data[1].to(device, non_blocking=True)
            modification_texts = [txt_processors["eval"](text) for text in batch_data[4]]
            reference_bboxes = batch_data[5] if len(batch_data) > 5 else None
            images_in_batch = reference_images.size(0)

            optimizer.zero_grad()
            
            blip_model.train()
            with torch.cuda.amp.autocast():
                loss_dict = blip_model(
                    samples={
                        "image": reference_images,
                        "target": target_images,
                        "text_input": modification_texts,
                        "reference_bbox": reference_bboxes if kwargs.get('highlight_training') else None
                    },
                    device=device,
                    current_epoch=epoch
                )

            loss = loss_dict['loss_all']
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            update_train_running_results_dict(train_running_results, loss_dict, images_in_batch)
            set_train_bar_description_dict(train_bar, epoch, num_epochs, train_running_results)

        loss_log_dict = {'epoch': epoch}
        for key in train_running_results.keys():
            if key != 'images_in_epoch':
                loss_log_dict[key] = float(train_running_results[key] / train_running_results['images_in_epoch'])

        training_log_frame = pd.concat([training_log_frame, pd.DataFrame(data=loss_log_dict, index=[0])])
        training_log_frame.to_csv(str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            blip_model.eval()

            avg_arithmetics = []

            for variant in val_variants:
                print(f"--- Validating on OACIRR [{variant}] ---")
                relative_val_dataset, classic_val_dataset, classic_val_dataset_bounding_box = val_datasets[variant]

                val_index_features, val_index_names = extract_index_blip_features(classic_val_dataset, blip_model, save_memory)

                if kwargs['bounding_box_width'] or kwargs['bounding_box_crop']:
                    val_index_features_bbox, val_index_names_bbox = extract_index_blip_features(classic_val_dataset_bounding_box, blip_model, save_memory)
                    results = compute_oacirr_bounding_box_val_metrics(
                        relative_val_dataset, blip_model, val_index_features, val_index_features_bbox,
                        val_index_names, val_index_names_bbox, txt_processors, save_memory=save_memory
                    )
                else:
                    results = compute_oacirr_val_metrics(
                        relative_val_dataset, blip_model, val_index_features, val_index_names, 
                        txt_processors, highlight_inference=kwargs['highlight_inference'], save_memory=save_memory
                    )

                recall_at1, recall_at5, recall_at10, recall_at50, class_recall_at1, class_recall_at3, class_recall_at5 = results
                recall_results = [recall_at1, recall_at5, recall_at10, recall_at50]

                results_dict = {
                    'R_ID@1': class_recall_at1,
                    'R_ID@3': class_recall_at3,
                    'R_ID@5': class_recall_at5,
                    'R@1': recall_at1,
                    'R@5': recall_at5,
                    'R@10': recall_at10,
                    'R@50': recall_at50,
                    'arithmetic_mean': mean(recall_results),
                    'harmonic_mean': harmonic_mean(recall_results),
                    'geometric_mean': geometric_mean(recall_results),
                }

                print(json.dumps(results_dict, indent=4))
                avg_arithmetics.append(results_dict['arithmetic_mean'])

                # Validation CSV Logging
                log_dict = {'epoch': epoch, **results_dict}
                validation_log_frame[variant] = pd.concat([validation_log_frame[variant], pd.DataFrame(data=log_dict, index=[0])])
                validation_log_frame[variant].to_csv(str(training_path / f'{variant.lower()}_validation_metrics.csv'), index=False)

            # Checkpoint Saving
            overall_arithmetic = mean(avg_arithmetics)

            if save_training:
                if save_best and overall_arithmetic > best_arithmetic:
                    best_arithmetic = overall_arithmetic
                    save_model('adafocal_finetune_best', epoch, blip_model, training_path)
                elif not save_best:
                    if train_variant == 'Union':
                        save_model(f'adafocal_finetune_union_epoch_{epoch}', epoch, blip_model, training_path)
                    elif train_variant != 'Union':
                        save_model(f'adafocal_finetune_{train_variant.lower()}_epoch_{epoch}', epoch, blip_model, training_path)


def finetune_fiq(train_dress_types: List[str], val_dress_types: List[str], num_epochs: int, blip_model_name: str,
                 blip_model_weight: str, vit_backbone: str, learning_rate: float, batch_size: int, validation_frequency: int,
                 transform: str, save_training: bool, save_best: bool, save_memory: bool, **kwargs):

    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    training_path = Path(kwargs['save_dir']) / f"FIQ_finetune_{blip_model_name}_{training_start}"
    training_path.mkdir(exist_ok=False, parents=True)

    blip_model, _, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=vit_backbone, is_eval=False, device=device)

    if blip_model_weight:
        blip_model_checkpoint = torch.load(blip_model_weight, map_location=device)
        msg = blip_model.load_state_dict(blip_model_checkpoint[blip_model.__class__.__name__], strict=False)
        print(f"Missing keys when loading weights: {msg.missing_keys}")

    input_dim = 224

    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        preprocess = targetpad_transform(kwargs['target_ratio'], input_dim)
        print(f"Target pad with target_ratio={kwargs['target_ratio']} preprocess pipeline is used")
    else:
        raise ValueError("Image preprocess transform should be in ['squarepad', 'targetpad']")

    data_root = kwargs['data_root']
    idx_to_dress_mapping = {}
    relative_val_datasets, classic_val_datasets = [], []

    for idx, dress_type in enumerate(val_dress_types):
        idx_to_dress_mapping[idx] = dress_type
        relative_val_datasets.append(FashionIQDataset(data_root, 'val',[dress_type], 'relative', preprocess))
        classic_val_datasets.append(FashionIQDataset(data_root, 'val', [dress_type], 'classic', preprocess))

    relative_train_dataset = FashionIQDataset(data_root, 'train', train_dress_types, 'relative', preprocess)
    relative_train_loader = DataLoader(dataset=relative_train_dataset, batch_size=batch_size, num_workers=kwargs['num_workers'],
                                       pin_memory=False, collate_fn=collate_fn, drop_last=True, shuffle=True)

    optimizer = optim.AdamW([{'params': filter(lambda p: p.requires_grad, blip_model.parameters()), 'lr': learning_rate, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay': 0.05}])
    scheduler_pct_start = min(1.5 / num_epochs, 0.95)
    scheduler = OneCycleLR(optimizer, max_lr=learning_rate, pct_start=scheduler_pct_start, div_factor=100., steps_per_epoch=len(relative_train_loader), epochs=num_epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_avg_recall = 0
    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    print('===== Training loop started =====')
    for epoch in range(num_epochs):
        train_running_results = {'images_in_epoch': 0}
        train_bar = tqdm(relative_train_loader, ncols=140, ascii=True)

        for idx, (reference_images, target_images, modification_texts, reference_names, target_names) in enumerate(train_bar):
            images_in_batch = reference_images.size(0)
            reference_images = reference_images.to(device, non_blocking=True)
            target_images = target_images.to(device, non_blocking=True)

            if len(modification_texts) == 2 and isinstance(modification_texts[0], (tuple, list)):
                modification_texts = list(zip(*modification_texts))

            flattened_texts = np.array(modification_texts).flatten().tolist()
            modification_texts = generate_randomized_fiq_caption(flattened_texts)
            modification_texts = [txt_processors["eval"](text) for text in modification_texts]

            optimizer.zero_grad()
            blip_model.train()

            with torch.cuda.amp.autocast():
                loss_dict = blip_model({
                    "reference_image": reference_images,
                    "target_image": target_images,
                    "modification_text": modification_texts
                })
                loss = loss_dict['loss_all']

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            update_train_running_results_dict(train_running_results, loss_dict, images_in_batch)
            set_train_bar_description_dict(train_bar, epoch, num_epochs, train_running_results)

        loss_log_dict = {'epoch': epoch}
        for key in train_running_results.keys():
            if key != 'images_in_epoch':
                loss_log_dict[key] = float(train_running_results[key] / train_running_results['images_in_epoch'])

        training_log_frame = pd.concat([training_log_frame, pd.DataFrame(data=loss_log_dict, index=[0])])
        training_log_frame.to_csv(str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            blip_model.eval()
            recalls_at10, recalls_at50 = [], []

            for relative_val_dataset, classic_val_dataset, idx in zip(relative_val_datasets, classic_val_datasets, idx_to_dress_mapping):

                index_features, index_names = extract_index_blip_features(classic_val_dataset, blip_model, save_memory)

                recall_at10, recall_at50 = compute_fiq_val_metrics(relative_val_dataset, blip_model, index_features, index_names, txt_processors, save_memory)

                recalls_at10.append(recall_at10)
                recalls_at50.append(recall_at50)

                torch.cuda.empty_cache()

            results_dict = {}
            for i in range(len(recalls_at10)):
                results_dict[f'{idx_to_dress_mapping[i]}_recall_at10'] = recalls_at10[i]
                results_dict[f'{idx_to_dress_mapping[i]}_recall_at50'] = recalls_at50[i]

            results_dict.update({
                f'average_recall_at10': mean(recalls_at10),
                f'average_recall_at50': mean(recalls_at50),
                f'average_recall': (mean(recalls_at50) + mean(recalls_at10)) / 2
            })

            print(json.dumps(results_dict, indent=4))

            # Validation CSV Logging
            log_dict = {'epoch': epoch}
            log_dict.update(results_dict)
            validation_log_frame = pd.concat([validation_log_frame, pd.DataFrame(data=log_dict, index=[0])])
            validation_log_frame.to_csv(str(training_path / 'validation_metrics.csv'), index=False)

            if save_training:
                if save_best and results_dict['average_recall'] > best_avg_recall:
                    best_avg_recall = results_dict['average_recall']
                    save_model('baseline_finetune_best', epoch, blip_model, training_path)
                elif not save_best:
                    save_model(f'baseline_finetune_epoch_{epoch}', epoch, blip_model, training_path)


def finetune_cirr(num_epochs: int, blip_model_name: str, blip_model_weight: str, vit_backbone: str, learning_rate: float, batch_size: int,
                  validation_frequency: int, transform: str, save_training: bool, save_best: bool, save_memory: bool, **kwargs):

    training_start = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
    training_path = Path(kwargs['save_dir']) / f"CIRR_finetune_{blip_model_name}_{training_start}"
    training_path.mkdir(exist_ok=False, parents=True)

    blip_model, _, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=vit_backbone, is_eval=False, device=device)

    if blip_model_weight:
        blip_model_checkpoint = torch.load(blip_model_weight, map_location=device)
        msg = blip_model.load_state_dict(blip_model_checkpoint[blip_model.__class__.__name__], strict=False)
        print(f"Missing keys when loading weights: {msg.missing_keys}")

    input_dim = 224

    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        preprocess = targetpad_transform(kwargs['target_ratio'], input_dim)
        print(f"Target pad with target_ratio={kwargs['target_ratio']} preprocess pipeline is used")
    else:
        raise ValueError("Image preprocess transform should be in ['squarepad', 'targetpad']")

    data_root = kwargs['data_root']

    relative_val_dataset = CIRRDataset(data_root, 'val', 'relative', preprocess)
    classic_val_dataset = CIRRDataset(data_root, 'val', 'classic', preprocess)

    relative_train_dataset = CIRRDataset(data_root, 'train', 'relative', preprocess)
    relative_train_loader = DataLoader(dataset=relative_train_dataset, batch_size=batch_size, num_workers=kwargs['num_workers'],
                                       pin_memory=False, collate_fn=collate_fn, drop_last=True, shuffle=True)

    optimizer = optim.AdamW([{'params': filter(lambda p: p.requires_grad, blip_model.parameters()), 'lr': learning_rate, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay': 0.05}])
    scheduler_pct_start = min(1.5 / num_epochs, 0.95)
    scheduler = OneCycleLR(optimizer, max_lr=learning_rate, pct_start=scheduler_pct_start, div_factor=100., steps_per_epoch=len(relative_train_loader), epochs=num_epochs)
    scaler = torch.cuda.amp.GradScaler()

    best_arithmetic = 0
    training_log_frame = pd.DataFrame()
    validation_log_frame = pd.DataFrame()

    print('===== Training loop started =====')
    for epoch in range(num_epochs):
        train_running_results = {'images_in_epoch': 0}
        train_bar = tqdm(relative_train_loader, ncols=140, ascii=True)

        for idx, (reference_images, target_images, modification_texts, reference_names, target_names, group_images) in enumerate(train_bar):
            images_in_batch = reference_images.size(0)
            reference_images = reference_images.to(device, non_blocking=True)
            target_images = target_images.to(device, non_blocking=True)
            modification_texts = [txt_processors["eval"](text) for text in modification_texts]

            optimizer.zero_grad()
            blip_model.train()

            with torch.cuda.amp.autocast():
                loss_dict = blip_model({
                    "reference_image": reference_images,
                    "target_image": target_images,
                    "modification_text": modification_texts
                })
                loss = loss_dict['loss_all']
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            update_train_running_results_dict(train_running_results, loss_dict, images_in_batch)
            set_train_bar_description_dict(train_bar, epoch, num_epochs, train_running_results)

        loss_log_dict = {'epoch': epoch}
        for key in train_running_results.keys():
            if key != 'images_in_epoch':
                loss_log_dict[key] = float(train_running_results[key] / train_running_results['images_in_epoch'])

        training_log_frame = pd.concat([training_log_frame, pd.DataFrame(data=loss_log_dict, index=[0])])
        training_log_frame.to_csv(str(training_path / 'train_metrics.csv'), index=False)

        if epoch % validation_frequency == 0:
            blip_model.eval()

            val_index_features, val_index_names = extract_index_blip_features(classic_val_dataset, blip_model)

            results = compute_cirr_val_metrics(relative_val_dataset, blip_model, val_index_features, val_index_names, txt_processors)
            group_recall_at1, group_recall_at2, group_recall_at3, recall_at1, recall_at5, recall_at10, recall_at50 = results

            results_dict = {
                'group_recall_at1': group_recall_at1,
                'group_recall_at2': group_recall_at2,
                'group_recall_at3': group_recall_at3,
                'recall_at1': recall_at1,
                'recall_at5': recall_at5,
                'recall_at10': recall_at10,
                'recall_at50': recall_at50,
                'mean(R@5+R_s@1)': (group_recall_at1 + recall_at5) / 2,
                'arithmetic_mean': mean(results),
                'harmonic_mean': harmonic_mean(results),
                'geometric_mean': geometric_mean(results)
            }

            print(json.dumps(results_dict, indent=4))

            log_dict = {'epoch': epoch}
            log_dict.update(results_dict)
            validation_log_frame = pd.concat([validation_log_frame, pd.DataFrame(data=log_dict, index=[0])])
            validation_log_frame.to_csv(str(training_path / 'validation_metrics.csv'), index=False)

            if save_training:
                if save_best and results_dict['arithmetic_mean'] > best_arithmetic:
                    best_arithmetic = results_dict['arithmetic_mean']
                    save_model('baseline_finetune_best', epoch, blip_model, training_path)
                elif not save_best:
                    save_model(f'baseline_finetune_epoch_{epoch}', epoch, blip_model, training_path)


def mcir_load_dataset():
    """Loads the input datasets."""
    print('Reading dataset ', args.dataset)
    transform = "targetpad"
    input_dim = 224
    target_ratio = 1.25
    if transform == "squarepad":
        preprocess = squarepad_transform(input_dim)
        print('Square pad preprocess pipeline is used')
    elif transform == "targetpad":
        preprocess = targetpad_transform(target_ratio, input_dim)
        print(f'Target pad with {target_ratio = } preprocess pipeline is used')
    else:
        raise ValueError("Preprocess transform should be in ['clip', 'squarepad', 'targetpad']")
    img_transform = preprocess
    if args.dataset == 'fashioniq':
        trainset = datasets.FashionIQ(
            path = args.fashioniq_path,
            transform=img_transform,
            noise_ratio=args.noise_ratio)
        trainset.shuffle()
    elif args.dataset == 'shoes':
        trainset = datasets.Shoes(
            path = args.shoes_path,
            transform=img_transform)
    elif args.dataset == 'cirr':
        trainset = datasets.CIRR(
            path = args.cirr_path,
            transform = img_transform,
            case_look=False,
            noise_ratio=args.noise_ratio
        )
        trainset.shuffle()
    elif args.dataset == 'mfashioniq':
        trainset = datasets.M_FashionIQ(
            path=args.mfashioniq_path,
            transform=img_transform,
            noise_ratio=args.noise_ratio) 
        trainset.shuffle() 

    elif args.dataset == 'mcirr':
        trainset = datasets.M_CIRR(
            path=args.mcirr_path,
            transform=img_transform,
            case_look=False,
            noise_ratio=args.noise_ratio)
        trainset.shuffle() 
   
    else:
        print('Invalid dataset', args.dataset)
        sys.exit()

    print('trainset size:', len(trainset))

    return trainset

def set_bn_eval(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm2d') != -1:
        m.eval() 

def mcir_create_model_and_optimizer():
    if args.model_name:
        blip_model_name = args.model_name.lower()
    else:
        dir_path = args.model_dir.rstrip('/') 
        raw_name = dir_path.split('/')[-2] 
        
        blip_model_name = raw_name.lower().replace("-", "")
        
    print(f"====== Auto-detected Model Registry Name: [{blip_model_name}] ======")
    
    backbone = "pretrain"
    model, vis_processors, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=backbone, is_eval=False, device=args.device)
    model.cuda()
    model.max_txt_len = 256

    optimizer = optim.AdamW(
        [{'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': args.lr,
          'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05}])

    return model, optimizer, txt_processors

def mcir_train(model, optimizer, dataloader, scaler, epoch):
    model.train()
    loss_avg = utils.RunningAverage()

    with tqdm(total=len(dataloader)) as t:
        for i, data in enumerate(dataloader):
            if args.dataset == 'fashion200k':
                assert type(data) is list
                img1 = np.stack([d['source_img_data'] for d in data])
                img1 = torch.from_numpy(img1).float().cuda()
                img2 = np.stack([d['target_img_data'] for d in data])
                img2 = torch.from_numpy(img2).float().cuda()
                mods = [str(d['mod']['str']) for d in data]
                mods = [t.encode('utf-8').decode('utf-8') for t in mods]
            else:
                img1 = data['source_img_data'].cuda()
                img2 = data['target_img_data'].cuda()
                mods = data['mod']['str']
                
            batch_weights = data.get('weights', torch.ones(img1.size(0))).cuda()

            optimizer.zero_grad()
            with autocast():
                samples = {
                    "image": img1, 
                    "target": img2, 
                    "text_input": mods, 
                    "weights": batch_weights
                }
                
                loss_dict = model(samples, args.device, current_epoch=epoch)
                total_loss = loss_dict['loss_all']
                display_loss = total_loss

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_avg.update(display_loss.item())
            
            t.set_postfix(loss='{:05.3f}'.format(loss_avg()))
            
            t.update()


def mcir_train_and_evaluate(model, optimizer, trainset, testset, txt_processors):
    if args.dataset == 'fashion200k':
        trainloader = trainset.get_loader(batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
    else:
        trainloader = dataloader.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)

    current_best_score = float('-inf')
    best_parameters_model = None
    scaler = GradScaler()
    epoches = args.num_epochs
    tolerance = 0
    
    is_habit = hasattr(model, "get_soft_labels")
    
    
    for epoch in range(epoches):
        tolerance += 1
        if tolerance == 10:
            break
            
        logging.info("Epoch {}/{}".format(epoch + 1, epoches))

        mcir_train(model, optimizer, trainloader, scaler, epoch)
        
        current_score = 0
        current_result = []
        test_metrics = {}

        if args.dataset == 'fashioniq':
            for ci, category in enumerate(['dress', 'shirt', 'toptee']):
                t = test.test(args, model, trainset, category, txt_processors)
                logging.info(f"{category} results: {t}")
                current_score = current_score + t[1][1]
                current_result.append(t)
            torch.save(model.state_dict(), os.path.join(args.model_dir, f'model_epoch_{epoch}.pth'))
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                best_json_path_combine = os.path.join(args.model_dir, "metrics_best.json")
                for _ in current_result:
                    for metric_name, metric_value in _:
                        test_metrics[metric_name] = metric_value
                utils.save_dict_to_json(test_metrics, best_json_path_combine)
                best_parameters_model = model
        elif args.dataset == 'cirr':
            torch.save(model.state_dict(), os.path.join(args.model_dir, f'model_epoch_{epoch}.pth'))
            from cirr_sub_BLIP2 import test_cirr_submit_result
            test_cirr_submit_result(
                model,
                save_dir=args.model_dir,
                testset=trainset,
                batch_size=128,
                name=f'epoch_{epoch}',
                txt_processors=txt_processors,
            )
            logging.info(f"CIRR submit JSON generated for epoch {epoch}.")
            current_score = 0

        elif args.dataset == 'mfashioniq':
            for ci, category in enumerate(['dress', 'shirt', 'toptee']):
                t = test.test(args, model, trainset, category, txt_processors) 
                logging.info(f"M-FashionIQ {category}: {t}")
                current_score = current_score + t[1][1]
                current_result.append(t)
            torch.save(model.state_dict(), os.path.join(args.model_dir, f'model_epoch_{epoch}.pth'))
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                best_json_path_combine = os.path.join(args.model_dir, "metrics_best.json")
                for _ in current_result:
                    for metric_name, metric_value in _:
                        test_metrics[metric_name] = metric_value
                utils.save_dict_to_json(test_metrics, best_json_path_combine)
                best_parameters_model = model

        elif args.dataset == 'mcirr':
            torch.save(model.state_dict(), os.path.join(args.model_dir, f'model_epoch_{epoch}.pth'))
            t = test.test_mcirr_valset(args, model, trainset, txt_processors)
            logging.info(f"M-CIRR val: {t}")
            current_score = t[0][1] + t[1][1] + t[2][1] + t[3][1] + t[4][1] + t[5][1] + t[6][1] 
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                best_json_path_combine = os.path.join(args.model_dir, "metrics_best.json")
                for metric_name, metric_value in t:
                    test_metrics[metric_name] = metric_value
                torch.save(model.state_dict(), os.path.join(args.model_dir, 'best_model.pth'))
                utils.save_dict_to_json(test_metrics, best_json_path_combine)
                best_parameters_model = model

        if args.dataset not in ['fashioniq', 'mfashioniq', 'mcirr']:
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                torch.save(model.state_dict(), os.path.join(args.model_dir, 'best_model.pth'))
                best_parameters_model = model

        if is_habit:
            logging.info("Extracting HABIT soft labels and similarity matrix for next epoch...")

    return current_best_score, test_metrics, best_parameters_model



def load_mcir_dependencies() -> None:
    global optim, dataloader, autocast, GradScaler, datasets, test
    global setproctitle

    import torch.optim as optim
    from torch.utils.data import dataloader
    from torch.cuda.amp import autocast as autocast, GradScaler
    import datasets
    import test as test
    import setproctitle


def build_oacir_parser() -> ArgumentParser:
    parser = ArgumentParser("ShapePhys OACIR training")
    parser.add_argument("--dataset", type=str, required=True, choices=['Fashion', 'Car', 'Product', 'Landmark', 'Union', 'CIRR', 'FashionIQ'], help="Dataset to train on")
    parser.add_argument("--data-root", type=str, default="./Datasets/OACIRR", help="Root directory of the dataset")
    parser.add_argument("--blip-model-name", type=str, default="oacir_adafocal", help="Model registry name")
    parser.add_argument("--blip-model-weight", type=str, default="", help="Path to pre-trained model weight")
    parser.add_argument("--vit-backbone", type=str, default="pretrain", help="pretrain for Vit-G, pretrain_vitL for ViT-L")
    parser.add_argument("--target-ratio", default=1.25, type=float, help="TargetPad target ratio")
    parser.add_argument("--transform", default="targetpad", type=str, choices=['squarepad', 'targetpad'])
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--num-epochs", default=50, type=int, help="Number of fine-tuning epochs")
    parser.add_argument("--learning-rate", default=1e-5, type=float, help="Learning rate")
    parser.add_argument("--batch-size", default=128, type=int, help="Batch size")
    parser.add_argument("--loss-align", default=1.0, type=float, help="Weight of Contrastive Alignment Loss")
    parser.add_argument("--highlight-training", action='store_true', help="Whether use region highlight strategy during training")
    parser.add_argument("--highlight-inference", action='store_true', help="Whether use region highlight strategy during inference")
    parser.add_argument("--text-entity", action='store_true', help="Add personalized entity prompt into the modification text")
    parser.add_argument("--bounding-box-width", default=0, type=int, help="Reference image bounding box width")
    parser.add_argument("--bounding-box-color", default="red", type=str, help="Reference image bounding box color")
    parser.add_argument("--bounding-box-crop", action='store_true', help="Crop bounding box region")
    parser.add_argument("--validation-frequency", default=1, type=int, help="Validation frequency expressed in epoch")
    parser.add_argument("--save-dir", type=str, default="./checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--save-training", action='store_true', help="Whether save the fine-tuning model")
    parser.add_argument("--save-best", action='store_true', help="Save only the best model during fine-tuning")
    parser.add_argument("--save-memory", action='store_true', help="Save extracted features on cpu")
    parser.add_argument("--noise-ratio", default=0.0, type=float, help="Noise ratio for training data")
    parser.add_argument("--seed", type=int)
    return parser


def run_oacir(argv: list[str] | None = None) -> None:
    parser = build_oacir_parser()
    parsed_args = parser.parse_args(argv)

    if parsed_args.seed:
        set_seed(parsed_args.seed)

    global training_hyper_params
    training_hyper_params = {
        "dataset": parsed_args.dataset,
        "data_root": parsed_args.data_root,
        "blip_model_name": parsed_args.blip_model_name,
        "blip_model_weight": parsed_args.blip_model_weight,
        "vit_backbone": parsed_args.vit_backbone,
        "target_ratio": parsed_args.target_ratio,
        "transform": parsed_args.transform,
        "num_workers": parsed_args.num_workers,
        "num_epochs": parsed_args.num_epochs,
        "learning_rate": parsed_args.learning_rate,
        "batch_size": parsed_args.batch_size,
        "loss_align": parsed_args.loss_align,
        "highlight_training": parsed_args.highlight_training,
        "highlight_inference": parsed_args.highlight_inference,
        "text_entity": parsed_args.text_entity,
        "bounding_box_width": parsed_args.bounding_box_width,
        "bounding_box_color": parsed_args.bounding_box_color,
        "bounding_box_crop": parsed_args.bounding_box_crop,
        "validation_frequency": parsed_args.validation_frequency,
        "save_dir": parsed_args.save_dir,
        "save_training": parsed_args.save_training,
        "save_best": parsed_args.save_best,
        "save_memory": parsed_args.save_memory,
        "seed": parsed_args.seed,
        "noise_ratio": parsed_args.noise_ratio,
    }

    if parsed_args.dataset in ['Fashion', 'Car', 'Product', 'Landmark', 'Union']:
        finetune_oacirr(train_variant=parsed_args.dataset, **training_hyper_params)
    elif parsed_args.dataset == 'CIRR':
        finetune_cirr(**training_hyper_params)
    elif parsed_args.dataset == 'FashionIQ':
        training_hyper_params.update({'train_dress_types': ['dress', 'toptee', 'shirt'], 'val_dress_types': ['dress', 'toptee', 'shirt']})
        finetune_fiq(**training_hyper_params)
    else:
        raise ValueError("Dataset should be in ['Fashion', 'Car', 'Product', 'Landmark', 'Union', 'CIRR', 'FashionIQ']")


def build_mcir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("ShapePhys MCIR training")
    parser.add_argument('--local_rank', default=os.getenv('LOCAL_RANK', -1), type=int)
    parser.add_argument('--dataset', default='cirr', help="data set type")
    parser.add_argument('--fashioniq_path', default="./data/CIR_data/fashion_iq_data/")
    parser.add_argument('--shoes_path', default="")
    parser.add_argument('--cirr_path', default="./cirr_data/CIRR/")
    parser.add_argument('--birds_path', default="")
    parser.add_argument('--Fashion200k_path', default="")
    parser.add_argument('--lasco_path', default="")
    parser.add_argument('--optimizer', default='adamw')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--crop_size', type=int, default=224)
    parser.add_argument('--dropout_rate', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--False_lr', type=float, default=1e-4)
    parser.add_argument('--clip_lr', type=float, default=1e-5)
    parser.add_argument('--False_clip_lr', type=float, default=1e-5)
    parser.add_argument('--img_encoder', type=str, default='ViT-B/16')
    parser.add_argument('--lr_decay', type=int, default=5)
    parser.add_argument('--lr_div', type=float, default=0.1)
    parser.add_argument('--clip_lr_div', type=float, default=0.1)
    parser.add_argument('--mfashioniq_path', default="./data/CIR_data/fashion_iq_data/")
    parser.add_argument('--mcirr_path', default="./cirr_data/CIRR/")
    parser.add_argument('--max_decay_epoch', type=int, default=10)
    parser.add_argument('--feature_dim', type=int, default=512)
    parser.add_argument('--noise_ratio', type=float, default=0.8, help='noise_ratio')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--model_dir', default='./test', help="Directory containing params.json")
    parser.add_argument('--model_name', default='', type=str, help="Model registry name. If empty, auto-parsed from model_dir.")
    parser.add_argument('--restore_file', default=None, help="Optional, name of the file in --model_dir containing weights to reload before training")
    parser.add_argument('--save_summary_steps', type=int, default=5)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--node', type=str, default='')
    parser.add_argument('--lambda_geo', type=float, default=0.5)
    parser.add_argument('--lambda_orth', type=float, default=0.1)
    parser.add_argument('--beta_kl', type=float, default=0.05, help='Weight for KL loss (Beta)')
    parser.add_argument('--gamma_decay', type=float, default=0.05, help='Decay factor for Harmony Score (Gamma)')
    parser.add_argument('--lambda_phy', type=float, default=1.0, help='Weight for Physical Consistency loss (Lambda)')
    return parser


def run_mcir(argv: list[str] | None = None) -> None:
    load_mcir_dependencies()

    global args
    args = build_mcir_parser().parse_args(argv)

    if args.dataset == "fashion200k":
        torch.multiprocessing.set_sharing_strategy('file_system')

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    warnings.filterwarnings("ignore")
    torch.set_num_threads(2)

    print("Here")
    os.makedirs(args.model_dir, exist_ok=True)
    utils.set_logger(os.path.join(args.model_dir, 'train.log'))

    setproctitle.setproctitle("python-c")

    print('Arguments:')
    for k in args.__dict__.keys():
        info = '    ' + k + ':' + str(args.__dict__[k])
        logging.info(info)

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    utils.set_logger(os.path.join(args.model_dir, 'train.log'))
    logging.info('Loading the datasets and model...')
    if args.dataset == "birds" or args.dataset == "fashion200k":
        trainset, testset = mcir_load_dataset()
    else:
        trainset = mcir_load_dataset()
        testset = None

    best_score = float('-inf')
    model, optimizer, txt_processors = mcir_create_model_and_optimizer()
    logging.info("Starting train for {} epoch(s)".format(args.num_epochs))
    _best_score, _metrics, current_model = mcir_train_and_evaluate(model, optimizer, trainset, testset, txt_processors)
    if _best_score > best_score:
        utils.save_dict_to_json(_metrics, os.path.join(args.model_dir, "metrics_best.json"))
        torch.save(current_model, os.path.join(args.model_dir, 'best_model.pt'))


def main() -> None:
    parser = argparse.ArgumentParser("Unified ShapePhys training")
    parser.add_argument("--task", choices=["oacir", "mcir"], required=True)
    parsed, remaining = parser.parse_known_args()

    if parsed.task == "oacir":
        run_oacir(remaining)
    elif parsed.task == "mcir":
        run_mcir(remaining)
    else:
        raise ValueError(f"Unsupported task: {parsed.task}")


if __name__ == "__main__":
    main()
