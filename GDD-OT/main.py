import os
import argparse
import torch
import torch.nn as nn
from tqdm import tqdm

from model.model import RaTSG, build_optimizer_and_scheduler
from util.data_util import load_video_features, save_json, load_json
from util.data_gen_light import gen_or_load_dataset
from util.data_loader_light_t7 import get_train_loader, get_test_loader
from util.runner_utils_light_t7 import set_th_config, convert_length_to_mask, filter_checkpoints, get_last_checkpoint, model_eval
from torch.utils.tensorboard import SummaryWriter
import random

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir', type=str, default='datasets', help='path to save processed dataset')
parser.add_argument('--task', type=str, default='charades_RF', help='[charades_RF,activitynet_RF] task')
parser.add_argument('--fv', type=str, default='i3d', help='[i3d] for visual features')
parser.add_argument('--max_pos_len', type=int, default=128, help='maximal position sequence length allowed')
parser.add_argument('--max_desc_len', type=int, default=50, help='maximal sentence length allowed')

parser.add_argument("--word_size", type=int, default=None, help="number of words")
parser.add_argument("--char_size", type=int, default=None, help="number of characters")
parser.add_argument("--word_dim", type=int, default=300, help="word embedding dimension")
parser.add_argument("--video_feature_dim", type=int, default=1024, help="video feature input dimension")
parser.add_argument("--char_dim", type=int, default=50, help="character dimension")
parser.add_argument("--dim", type=int, default=128, help="hidden size")
parser.add_argument("--intermediate_size", type=int, default=256, help="intermediate_size")
parser.add_argument("--n_heads", type=int, default=8, help="num_attention_heads")
parser.add_argument("--input_drop_rate", type=float, default=0.1, help="dropout rate")
parser.add_argument("--drop_rate", type=float, default=0.2, help="dropout rate")
parser.add_argument("--num_hidden_layers", type=int, default=4, help="num_hidden_layers")
parser.add_argument('--hidden_act', type=str, default='gelu', help='')
parser.add_argument("--initializer_range", type=float, default=0.02, help="initializer_range")

parser.add_argument("--gama", type=float, default=10.0, help="gama for bce loss(relation loss)")
parser.add_argument("--beta", type=float, default=10.0, help="beta for bf-loss(fore loss)")

# Module 1 (GDD-OT) parameters & ablation switches
parser.add_argument("--tau_ot", type=float, default=0.5, help="temperature scaling for native cosine similarity S")
parser.add_argument("--ot_rho", type=float, default=0.3, help="quantile ratio rho for adaptive dustbin threshold z")
parser.add_argument("--ot_eps", type=float, default=0.2, help="entropy regularization epsilon in Log-Sinkhorn")
parser.add_argument("--sinkhorn_iters", type=int, default=5, help="number of Log-domain Sinkhorn iterations T")
parser.add_argument("--aca_sigmas", type=str, default="1,2,4", help="comma-separated Gaussian smoothing sigmas or 'none'")
parser.add_argument("--mu_ot", type=float, default=0.3, help="foreground-background transport margin mu_ot")
parser.add_argument("--tau_nce", type=float, default=0.07, help="temperature tau_nce for foreground-text InfoNCE")
parser.add_argument("--neg_sim_thresh", type=float, default=0.5, help="centered GloVe cosine threshold for clean_glove mode")
parser.add_argument("--lambda_ot", type=float, default=1.0, help="loss weight lambda_ot for L_dustbin")
parser.add_argument("--lambda_fg", type=float, default=0.5, help="loss weight lambda_fg for L_fg-NCE")

parser.add_argument("--neg_sample_mode", type=str, default="derangement", choices=["derangement", "cyclic", "clean_glove"],
                    help="negative sampling strategy: derangement (E1-E4), cyclic (baseline), clean_glove (old M1)")
parser.add_argument("--ot_marginal_mode", type=str, default="modal_symmetric", choices=["modal_symmetric", "length_coupled"],
                    help="OT marginal distribution: modal_symmetric (E2-E4) or length_coupled (old M1)")
parser.add_argument("--ot_dustbin_mass", type=float, default=1.0, help="dustbin mass ratio gamma for modal_symmetric marginals")
parser.add_argument("--ot_pool_mode", type=str, default="residual_mod", choices=["residual_mod", "replace"],
                    help="pooling fusion: residual_mod (E3-E4, keeps FusionModule) or replace (old M1)")
parser.add_argument("--inject_ot_stats", action="store_true", help="inject [s_fg_cos, m_dust_bar, m_unmatched_q_bar] into signal_gennerator (259d)")
parser.add_argument("--dustbin_gate", action="store_true", help="gate fg_video_feat by (1 - m_dust_bar)")
parser.add_argument("--nce_proj_head", action="store_true", help="use decoupled linear projection head for L_fg-NCE & s_fg_cos (E4)")

parser.add_argument("--threshold", type=float, default=0.6, help="threshold for case discrimination")
parser.add_argument("--gpu_idx", type=str, default="0", help="GPU index")
parser.add_argument("--seed", type=int, default=12345, help="random seed")
parser.add_argument("--mode", type=str, default="train", help="[train | test]")
parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
parser.add_argument("--batch_size", type=int, default=16, help="batch size")
parser.add_argument("--num_train_steps", type=int, default=None, help="number of training steps")
parser.add_argument("--init_lr", type=float, default=0.0001, help="initial learning rate")
parser.add_argument("--low_lr", type=float, default=0.01, help="initial learning rate")
parser.add_argument("--clip_norm", type=float, default=1.0, help="gradient clip norm")
parser.add_argument("--warmup_proportion", type=float, default=0.0, help="warmup proportion")
parser.add_argument("--period", type=int, default=100, help="training loss print period")
parser.add_argument('--model_dir', type=str, default='checkpoints', help='path to save trained model weights')
parser.add_argument('--model_name', type=str, default='RaTSG_GDD', help='model name')
parser.add_argument('--suffix', type=str, default=None, help='set to the last `_xxx` in ckpt repo to eval results')
parser.add_argument('--test_name', type=str, default='newcharades_sta_test.json', help='test_file name')
parser.add_argument('--val_name', type=str, default='newcharades_sta_test.json', help='val_file name')
parser.add_argument('--pretrain', type=str, default=None, help='pretrain checkpoint dir')
parser.add_argument('--train_nums_rate', type=float, default=1., help='train datasets rate')

configs = parser.parse_args()

torch.set_num_threads(1)
set_th_config(configs.seed)

dataset = gen_or_load_dataset(configs)
configs.char_size = dataset['n_chars']
configs.word_size = dataset['n_words']

dataset_name = configs.task.split("_")[0]
visual_features = load_video_features(os.path.join('data', 'features', dataset_name, configs.fv), configs.max_pos_len)
train_dataset = dataset['train_set'] if configs.train_nums_rate == 1. else random.sample(dataset['train_set'], int(len(dataset['train_set']) * configs.train_nums_rate))

train_loader = get_train_loader(dataset=train_dataset, video_features=visual_features, configs=configs)
val_loader = get_test_loader(dataset=dataset['val_set'], video_features=visual_features, configs=configs)
test_loader = get_test_loader(dataset=dataset['test_set'], video_features=visual_features, configs=configs)

configs.num_train_steps = len(train_loader) * configs.epochs
num_train_batches = len(train_loader)
print(num_train_batches)

cuda_str = 'cuda' if configs.gpu_idx is None else 'cuda:{}'.format(configs.gpu_idx)
device = torch.device(cuda_str if torch.cuda.is_available() else 'cpu')

run_tag = '_'.join([configs.model_name, configs.task, configs.fv, str(configs.max_pos_len)])
if configs.suffix is not None:
    run_tag = run_tag + '_' + configs.suffix
home_dir = os.path.join(configs.model_dir, run_tag)
tbwriter = SummaryWriter(os.path.join('tensorboard', run_tag))
model_dir = os.path.join(home_dir, "model")

if configs.mode.lower() == 'train':
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    eval_period = num_train_batches
    print(eval_period)
    save_json(vars(configs), os.path.join(model_dir, 'configs.json'), sort_keys=True, save_pretty=True)

    model = RaTSG(configs=configs, word_vectors=dataset['word_vector']).to(device)
    if configs.pretrain is not None:
        filename = get_last_checkpoint(configs.pretrain, suffix='t7')
        model.load_state_dict(torch.load(filename), strict=False)

    optimizer, scheduler = build_optimizer_and_scheduler(model, configs=configs)
    best_score = 0.0
    score_writer = open(os.path.join(model_dir, "eval_results.txt"), mode="w", encoding="utf-8")
    print('start training...', flush=True)
    global_step = 0
    for epoch in range(configs.epochs):
        model.train()
        for data in tqdm(train_loader, total=num_train_batches, desc='Epoch %3d / %3d' % (epoch + 1, configs.epochs)):
            global_step += 1
            records, vfeats, vfeat_lens, word_ids, char_ids, s_labels, e_labels, f_labels, h_labels = data
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            s_labels, e_labels, f_labels, h_labels = s_labels.to(device), e_labels.to(device), f_labels.to(device), h_labels.to(device)

            query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            video_mask = convert_length_to_mask(vfeat_lens, max_len=configs.max_pos_len).to(device)

            ce_loss, bce_loss, bf_loss, dustbin_loss, fg_nce_loss = model(
                word_ids, char_ids, vfeats, video_mask, query_mask,
                s_labels, e_labels, f_labels, h_labels, is_train=True
            )
            tbwriter.add_scalar('Train_l/boundary_loss', ce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/relation_loss', bce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/fore_loss', bf_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/dustbin_ot_loss', dustbin_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/fg_nce_loss', fg_nce_loss.item(), global_step)
            tbwriter.add_scalar('Train_l/dustbin_bias', model.gdd_ot.dustbin_bias.item(), global_step)
            if model.ot_mod_alpha is not None:
                tbwriter.add_scalar('Train_l/ot_mod_alpha', model.ot_mod_alpha.item(), global_step)

            total_loss = (
                ce_loss
                + configs.gama * bce_loss
                + configs.beta * bf_loss
                + configs.lambda_ot * dustbin_loss
                + configs.lambda_fg * fg_nce_loss
            )
            tbwriter.add_scalar('Train_l/loss Total', total_loss.item(), global_step)

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), configs.clip_norm)
            optimizer.step()
            scheduler.step()

            if global_step % eval_period == 0 or global_step % num_train_batches == 0:
                model.eval()
                r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health = model_eval(
                    model=model, data_loader=val_loader, device=device,
                    max_pos_len=configs.max_pos_len, threshold=configs.threshold,
                    mode='val', epoch=epoch + 1, global_step=global_step, return_health=True
                )

                print(
                    '\nEpoch: %2d | Step: %5d | r1i3: %.2f | r1i5: %.2f | r1i7: %.2f | mIoU: %.2f | acc: %.2f (Has: %.2f, No: %.2f)'
                    % (epoch + 1, global_step, r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, health["acc_has"], health["acc_no"]),
                    flush=True
                )
                print(
                    '  [Health] PosOnly-mIoU: %.2f | AUROC(comb/srel/smax/dust/cos): %.4f/%.4f/%.4f/%.4f/%.4f | m_dust(Pos/Neg): %.3f/%.3f | b_z: %.3f'
                    % (
                        health["pos_only_miou"], health["auc_comb"], health["auc_srel"], health["auc_smax"],
                        health["auc_dust"], health["auc_cos"], health["pos_dust"], health["neg_dust"],
                        model.gdd_ot.dustbin_bias.item()
                    ),
                    flush=True
                )

                tbwriter.add_scalar('Test/miou', mi_ans, global_step)
                tbwriter.add_scalar('Test/acc', mi_accs, global_step)
                for hk, hv in health.items():
                    tbwriter.add_scalar(f'Val_health/{hk}', hv, global_step)

                score_writer.write(score_str)
                score_writer.flush()

                if mi_ans >= best_score:
                    best_score = mi_ans
                    torch.save(model.state_dict(), os.path.join(model_dir, '{}_{}.t7'.format(configs.model_name, global_step)))
                    filter_checkpoints(model_dir, suffix='t7', max_to_keep=3)

                model.train()
    score_writer.close()
    tbwriter.close()

elif configs.mode.lower() == 'test':
    print(model_dir)
    if not os.path.exists(model_dir):
        raise ValueError('No pre-trained weights exist')
    pre_configs = load_json(os.path.join(model_dir, "configs.json"))
    cli_mode, cli_thr, cli_gpu, cli_bs = configs.mode, configs.threshold, configs.gpu_idx, configs.batch_size
    parser.set_defaults(**pre_configs)
    configs = parser.parse_args()
    configs.mode, configs.threshold, configs.gpu_idx, configs.batch_size = cli_mode, cli_thr, cli_gpu, cli_bs

    model = RaTSG(configs=configs, word_vectors=dataset['word_vector']).to(device)
    filename = get_last_checkpoint(model_dir, suffix='t7')
    model.load_state_dict(torch.load(filename, map_location=device))

    model.eval()
    r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health = model_eval(
        model=model, data_loader=test_loader, device=device, max_pos_len=configs.max_pos_len,
        threshold=configs.threshold, mode='test', epoch=None, global_step=None, return_health=True
    )

    print("\n" + "\x1b[1;31m" + "Rank@1, IoU_ans=0.3:\t{:.2f}".format(r1i3_ans) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU_ans=0.5:\t{:.2f}".format(r1i5_ans) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "Rank@1, IoU_ans=0.7:\t{:.2f}".format(r1i7_ans) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "{}:\t{:.2f}".format("mean IoU_ans".ljust(15), mi_ans) + "\x1b[0m", flush=True)
    print("\x1b[1;31m" + "acc:\t{:.2f} (Has: {:.2f}, No: {:.2f})".format(mi_accs, health["acc_has"], health["acc_no"]) + "\x1b[0m", flush=True)
    print(score_str, flush=True)
