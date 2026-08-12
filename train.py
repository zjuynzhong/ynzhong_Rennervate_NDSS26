import argparse
import os
import torch
import yaml
import torch.nn as nn
import pickle
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import shutil
from utils import get_model, get_param_num, get_trian_data_loader, \
                    get_loss, get_eval_data_loader, compute_loss, evaluate


path_to_train_config = "./config/train.yaml"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def remove_ckpt(train_config, ckpt_log: list):
    """
    cur_ckpt = [(step, eval_loss), ]
    """
    max_loss_num = train_config["save_param"]["max_loss_num"]
    max_cur_num = train_config["save_param"]["max_cur_num"]
    loss_lst = list(ckpt_log)
    loss_lst.sort(key=lambda x: x[1])
    step_lst = list(ckpt_log)
    step_lst.sort(key=lambda x: -x[0])

    for log in ckpt_log:
        if log not in loss_lst[:max_loss_num] and log not in step_lst[:max_cur_num]:
            os.remove(os.path.join(train_config["path"]["ckpt_path"],
                                   "{}.pth.tar".format(log[0])))
            ckpt_log.remove(log)



def main(args, train_config):
    # Get dataset
    loader = get_trian_data_loader(train_config)
    eval_loader = get_eval_data_loader(train_config)

    # Prepare model
    model, optimizer = get_model(train_config, args=args, device=device, train=True)
    model = nn.DataParallel(model)
    num_param = get_param_num(model)
    Loss = get_loss(train_config, device=device)
    print("Number of Model Parameters:", num_param)

    # Init logger
    for p in train_config["path"].values():
        os.makedirs(p, exist_ok=True)
    train_log_path = os.path.join(train_config["path"]["log_path"], "train")
    val_log_path = os.path.join(train_config["path"]["log_path"], "val")
    yaml_log_path = os.path.join(train_config["path"]["log_path"], "train.yaml")
    os.makedirs(train_log_path, exist_ok=True)
    os.makedirs(val_log_path, exist_ok=True)
    train_logger = SummaryWriter(train_log_path)
    val_logger = SummaryWriter(val_log_path)
    try:
        shutil.copy2(args.train_config, yaml_log_path)
    except:
        pass

    # init ckpt_log
    ckpt_log_path = "{}/ckpt_log.pkl".format(train_config["path"]["log_path"])
    if args.restore_step:
        with open(ckpt_log_path, 'rb') as file:
            ckpt_log = pickle.load(file)
    else:
        ckpt_log = []
    
    # Training
    step = args.restore_step + 1
    epoch = 1
    grad_acc_step = train_config["optimizer"]["grad_acc_step"]  # gradient accumulate
    grad_clip_thresh = train_config["optimizer"]["grad_clip_thresh"]
    total_step = train_config["step"]["total_step"]
    log_step = train_config["step"]["log_step"]
    val_step = train_config["step"]["val_step"]

    outer_bar = tqdm(total=total_step, desc="Training", position=0)
    outer_bar.n = args.restore_step
    outer_bar.update()     

    while True:
        inner_bar = tqdm(total=len(loader), desc="Epoch {}".format(epoch), position=1)
        for data, labels in loader:
      
            loss = compute_loss(model, data, labels, Loss, device=device)
            loss /= grad_acc_step
            loss.backward()

            if step % grad_acc_step == 0:
                # Clipping gradients to avoid gradient explosion
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_thresh)

                # Update weights
                optimizer.step_and_update_lr()
                optimizer.zero_grad()
                
            if step % log_step == 0:
                message1 = "Step {}/{}, ".format(step, total_step)
                message2 = "Loss: {:.4f}".format(loss.item())

                with open(os.path.join(train_log_path, "log.txt"), "a") as f:
                    f.write(message1 + message2 + "\n")

                outer_bar.write(message1 + message2)

                train_logger.add_scalar("Loss", loss.item(), step)
                
            if step % val_step == 0:
                model.eval()
                message, eval_loss = evaluate(model, step, eval_loader, Loss, logger=val_logger, device=device)
                with open(os.path.join(val_log_path, "log.txt"), "a") as f:
                    f.write(message + "\n")
                outer_bar.write(message)
                model.train()

                torch.save({"model": model.module.state_dict(),
                            "optimizer": optimizer._optimizer.state_dict(),},
                           os.path.join(train_config["path"]["ckpt_path"],
                                        "{}.pth.tar".format(step),),) # save ckpt
                
                ckpt_log.append((step, eval_loss))
                remove_ckpt(train_config, ckpt_log)
                with open(ckpt_log_path, 'wb') as file:
                    pickle.dump(ckpt_log, file)

            if step == total_step:
                quit()
            step += 1
            outer_bar.update(1)
            inner_bar.update(1)
        epoch += 1
        loader = get_trian_data_loader(train_config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore_step", type=int, default=0)
    parser.add_argument(
        "--train_config", type=str, default=path_to_train_config
    )
    args = parser.parse_args()
    train_config = yaml.load(open(args.train_config, "r"), Loader=yaml.FullLoader)
    main(args, train_config)