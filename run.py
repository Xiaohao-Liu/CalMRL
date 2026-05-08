import os 
import json
import torch
import torch.distributed as dist
from utils.args import get_args,logging_cfgs
from utils.initialize import initialize
from utils.build_model import build_model
from utils.build_optimizer import build_optimizer 
from utils.build_dataloader import create_train_dataloaders, create_val_dataloaders
from utils.pipeline import train, test
import wandb
from tqdm import tqdm
from easydict import EasyDict as edict



def main():

    ### init 

    args = get_args()
    initialize(args)

    ### logging cfgs
    logging_cfgs(args)   

    if dist.get_rank() == 0: 
        wandb.init(
        project ="PMRL",
        name = args.run_cfg.log_name,
        )

    args.model_cfg.log_name = args.run_cfg.log_name
    if args.run_cfg.mode == 'training':

        ### create datasets and dataloader
        train_loader = create_train_dataloaders(args)
        val_loaders = create_val_dataloaders(args)

        ### build model and optimizer

       
        model, optimizer_ckpt, start_step = build_model(args)

        optimizer = build_optimizer(model, args, optimizer_ckpt)


        ### start evaluation
        if args.run_cfg.first_eval or args.run_cfg.zero_shot:
            test(model, val_loaders, args.run_cfg)                                 
            if args.run_cfg.zero_shot:
                return 

        ### start training


        train(model, optimizer, train_loader, val_loaders, args.run_cfg, start_step = start_step, verbose_time=False)

    elif args.run_cfg.mode == 'testing':
        ### build model
        model,_,_ = build_model(args)

        ### create datasets and dataloader
        val_loaders = create_val_dataloaders(args)

        ### start evaluation
        # test(model, val_loaders, args.run_cfg)   
        if not args.model_cfg.feature_inference:
            test(model, val_loaders, args.run_cfg)
        else:
            feat_name_list = ['feat_t']
            if "mini" in args.run_cfg.log_name:
                num_batch = 20
            else:
                num_batch = None
            for task, loader in val_loaders.items():
                feats = None
                text = []
                if os.path.exists(f'./pami_features/{args.run_cfg.log_name}_{task}_feature.pt'):
                    continue
                for i, batch in tqdm(enumerate(loader), total=len(loader)):
                    if num_batch is not None and i >= num_batch:
                        break
                    batch = edict(batch)
                    evaluation_dict= model(batch, task.split('--')[0], compute_loss=False)
                    text += batch['raw_captions'] 
                    
                    stacked_features = []
                    if "feat_v" in evaluation_dict:
                        stacked_features.append(evaluation_dict['feat_v'].detach().cpu())
                    if "feat_a" in evaluation_dict:
                        stacked_features.append(evaluation_dict['feat_a'].detach().cpu())
                    if "feat_t" in evaluation_dict:
                        stacked_features.append(evaluation_dict['feat_t'].detach().cpu())
                    if "feat_s" in evaluation_dict:
                        stacked_features.append(evaluation_dict['feat_s'].detach().cpu())
                    
                    if "condition_feats_tvas" in evaluation_dict:
                        condition_feats = evaluation_dict['condition_feats_tvas'].detach().cpu()
                    elif "condition_feats_tva" in evaluation_dict:
                        condition_feats = evaluation_dict['condition_feats_tva'].detach().cpu()
                    elif "condition_feats_tv" in evaluation_dict:
                        condition_feats = evaluation_dict['condition_feats_tv'].detach().cpu()
                    elif "condition_feats_ta" in evaluation_dict:
                        condition_feats = evaluation_dict['condition_feats_ta'].detach().cpu()
                    else:
                        raise ValueError(f"condition_feats not found for task {task}")
                        
                    feats_ = {"feats": torch.stack(stacked_features, dim=1).detach().cpu(), "condition_feats": condition_feats}
                    
                    if feats is None:
                        feats = feats_
                    else:
                        feats["feats"] = torch.cat([feats["feats"], feats_["feats"]], dim=0).detach().cpu()
                        feats["condition_feats"] = torch.cat([feats["condition_feats"], feats_["condition_feats"]], dim=0).detach().cpu()
                        feats["text"] = text
                        
                torch.save(feats, f'./pami_features/{args.run_cfg.log_name}_{task}_feature.pt')       
                # return


if __name__ == "__main__":
    main()
