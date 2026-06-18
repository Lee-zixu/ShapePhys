import os 
import sys
import argparse
import logging
import warnings 
import time 
import itertools
import random

import numpy as np 
import torch 
import torch.optim as optim 
from torch.utils.data import dataloader
from tqdm import tqdm

import utils
import datasets
import test_BLIP2 as test
from data_utils import squarepad_transform, targetpad_transform
from torch.cuda.amp import autocast as autocast, GradScaler

import setproctitle
from lavis.models.blip2_models import shapephys
from lavis.models import load_model_and_preprocess
from cirr_sub_BLIP2 import test_cirr_submit_result
proc_title = "python-c"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
setproctitle.setproctitle(proc_title) 
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

from torch.optim.lr_scheduler import CosineAnnealingLR

parser = argparse.ArgumentParser()
parser.add_argument('--local_rank', default=os.getenv('LOCAL_RANK', -1), type=int)
parser.add_argument('--dataset', default = 'cirr', help = "data set type")
parser.add_argument('--fashioniq_path', default = ".")
parser.add_argument('--shoes_path', default = "")
parser.add_argument('--cirr_path', default = ".")

parser.add_argument('--optimizer', default = 'adamw')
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


parser.add_argument('--max_decay_epoch', type=int, default=10) 
parser.add_argument('--feature_dim', type=int, default=512)


parser.add_argument('--noise_ratio', type=float, default=0.8,help='noise_ratio')

parser.add_argument('--device',type=str , default='cuda:0')

parser.add_argument('--model_dir', default='./test',
                    help="Directory containing params.json")
parser.add_argument('--restore_file', default=None,
                    help="Optional, name of the file in --model_dir containing weights to reload before \
                    training")  # 'best' or 'train'
parser.add_argument('--save_summary_steps', type=int, default=5)
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--node', type=str, default='')

parser.add_argument('--lambda_geo', type=float, default=0.5)
parser.add_argument('--lambda_orth', type=float, default=0.1)
parser.add_argument('--lambda_phy', type=float, default=1.0, help="Weight for physical consistency loss")
parser.add_argument('--beta_kl', type=float, default=0.05, help="Weight for KL divergence loss")
parser.add_argument('--gamma_decay', type=float, default=0.05, help="Decay coefficient for harmony score")
args = parser.parse_args()
if args.dataset == "fashion200k":
    torch.multiprocessing.set_sharing_strategy('file_system')


def load_dataset():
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
    else:
        print('Invalid dataset', args.dataset)
        sys.exit()

    print('trainset size:', len(trainset))

    return trainset

def set_bn_eval(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm2d') != -1:
        m.eval() 

def create_model_and_optimizer():
    blip_model_name = "ShapePhys"
    backbone = "pretrain"
    model, vis_processors, txt_processors = load_model_and_preprocess(name=blip_model_name, model_type=backbone, is_eval=False, device=args.device)
    model.noise_ratio = args.noise_ratio
    model.cuda()

    lr_proj = 1e-4
    lr_audit = 1e-4
    lr_intent = 1e-4
    lr_up = 1e-4
    lr_gate = 1e-4
    weight_decay = 0.05
    param_groups = [
        {"params": model.proj_LL.parameters(), "lr": lr_proj, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.proj_HL.parameters(), "lr": lr_proj, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.proj_LH.parameters(), "lr": lr_proj, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.proj_HH.parameters(), "lr": lr_proj, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.audit_W_q.parameters(), "lr": lr_audit, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.audit_W_k.parameters(), "lr": lr_audit, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.audit_W_v.parameters(), "lr": lr_audit, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.intent_mlp.parameters(), "lr": lr_intent, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.up_proj.parameters(), "lr": lr_up, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": model.gate_net.parameters(), "lr": lr_gate, "weight_decay": weight_decay, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
        {"params": [p for n,p in model.named_parameters()
                    if p.requires_grad and
                    not n.startswith(("proj_","audit_","intent_mlp","up_proj","gate_net"))],
         "lr": args.lr, 'betas': (0.9, 0.98), 'eps': 1e-7, 'weight_decay':0.05},
    ]
    
    optimizer = optim.AdamW(param_groups)

    return model, optimizer, txt_processors


def train(model, optimizer, dataloader, scaler, epoch, txt_processors,step):
    model.train()
    model.apply(set_bn_eval)
    summ = []
    loss_avg = utils.RunningAverage()
    with tqdm(total=len(dataloader)) as t:
        for i, data in enumerate(dataloader):
            img1 = data['source_img_data'].cuda()
            img2 = data['target_img_data'].cuda()
            mods = data['mod']['str']
            captions = [txt_processors["eval"](caption) for caption in mods]
            optimizer.zero_grad()
            with autocast():
                samples={"image":img1, "target":img2, "text_input":captions}
                if 'weights' in data:
                    samples['weights'] = data['weights'].cuda()
                
                loss_dict = model(samples, args.device, current_epoch=epoch)
                total_loss = 0.
                total_loss = loss_dict['Negative_oriented'] + loss_dict['loss_kl'] + loss_dict['Rectification_oriented'] + loss_dict['loss_phy']


            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if i % args.save_summary_steps == 0:
                summary_batch = {}
                summary_batch['total_loss'] = total_loss.item()
                summ.append(summary_batch)
            loss_avg.update(total_loss.item())
            t.set_postfix(loss='{:05.3f}'.format(loss_avg()), Negative_oriented='{:05.3f}'.format(loss_dict['Negative_oriented'].item()), loss_kl='{:05.3f}'.format(loss_dict['loss_kl'].item()), Rectification_oriented='{:05.3f}'.format(loss_dict['Rectification_oriented'].item()), loss_phy='{:05.3f}'.format(loss_dict['loss_phy'].item()))
            t.update()


def train_and_evaluate(model, optimizer, trainset, testset, txt_processors):

    trainloader = dataloader.DataLoader(trainset,
                                batch_size=args.batch_size,
                                shuffle=True,
                                drop_last=True,
                                num_workers=args.num_workers)
    
    current_best_score = float('-inf')
    best_parameters_model = None
    scaler = GradScaler()
    epoches = args.num_epochs
    tolerance = 0
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=1e-6
    )
    for epoch in range(epoches):
        step=epoch+1
        tolerance += 1
        if tolerance == 10:
            break

        logging.info("Epoch {}/{}".format(epoch, epoches))
        train(model, optimizer, trainloader, scaler, epoch, txt_processors,step=step)
        current_score = 0
        current_result = []
        if args.dataset == 'fashioniq':
            for ci, category in enumerate(['dress', 'shirt', 'toptee']):
                t = test.test(args, model, trainset, category, txt_processors)
                logging.info(t)
                current_score = current_score + t[1][1]
                current_result.append(t)

            torch.save(model, os.path.join(args.model_dir, f'model_epoch_{epoch}.pt'))
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                best_json_path_combine = os.path.join(
                        args.model_dir, "metrics_best.json")
                test_metrics = {}
                
                for _ in current_result:
                    for metric_name, metric_value in _:
                        test_metrics[metric_name] = metric_value
                
                utils.save_dict_to_json(test_metrics, best_json_path_combine)
                best_parameters_model = model
        else:
            
            if args.dataset == 'shoes':
                t = test.test(args, model, trainset, 'shoes', txt_processors)
                logging.info(t)
                current_score = current_score + t[1][1] + t[2][1]
            elif args.dataset == 'cirr':
                torch.save(model, os.path.join(args.model_dir, f'model_epoch_{epoch}.pt'))
                t = test.test_cirr_valset(args, model, trainset, txt_processors)
                logging.info(t)
                current_score = t[0][1] + t[1][1] + t[2][1] + t[3][1] + t[4][1] + t[5][1] + t[6][1] # mean best
                test_cirr_submit_result(model, save_dir=args.model_dir, testset=trainset, batch_size=128, name=f'epoch_{epoch}', txt_processors=txt_processors)
            if current_score > current_best_score:
                current_best_score = current_score
                tolerance = 0
                best_json_path_combine = os.path.join(
                        args.model_dir, "metrics_best.json")
                test_metrics = {}
                for metric_name, metric_value in t:
                    test_metrics[metric_name] = metric_value
                torch.save(model, os.path.join(args.model_dir, 'best_model.pt'))
                utils.save_dict_to_json(test_metrics, best_json_path_combine)
                best_parameters_model = model 
        
    return current_best_score, test_metrics, best_parameters_model



if __name__ == '__main__':
    print("Here")
    os.makedirs(args.model_dir, exist_ok=True)
    utils.set_logger(os.path.join(args.model_dir, 'train.log'))
    import setproctitle

    proc_title = "python-c"
    setproctitle.setproctitle(proc_title) 
    print('Arguments:')
    for k in args.__dict__.keys():
        info = '    '+k+':'+str(args.__dict__[k])
        logging.info(info)

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    utils.set_logger(os.path.join(args.model_dir, 'train.log'))
    logging.info('Loading the datasets and model...')
    trainset = load_dataset()
    testset = None

    best_score = float('-inf')
    model, optimizer, txt_processors = create_model_and_optimizer()
    logging.info("Starting train for {} epoch(s)".format(args.num_epochs))
    _best_score, _metrics, current_model = train_and_evaluate(model, optimizer, trainset, testset,  txt_processors)
    if _best_score > best_score:
        best_score = _best_score
        utils.save_dict_to_json(_metrics, os.path.join(args.model_dir, "metrics_best.json"))
        torch.save(current_model, os.path.join(args.model_dir, 'best_model.pt'))
        model.lambda_phy = args.lambda_phy
        model.beta_kl = args.beta_kl
        model.gamma.data.fill_(args.gamma_decay)
        model.gamma.requires_grad = False