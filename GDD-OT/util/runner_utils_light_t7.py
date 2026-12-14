import os
import glob
import random
import numpy as np
import torch
import torch.utils.data
import torch.backends.cudnn
from tqdm import tqdm
from util.data_util import index_to_time


def set_th_config(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def filter_checkpoints(model_dir, suffix='t7', max_to_keep=5):
    model_paths = glob.glob(os.path.join(model_dir, '*.{}'.format(suffix)))
    if len(model_paths) > max_to_keep:
        model_file_dict = dict()
        suffix_len = len(suffix) + 1
        for model_path in model_paths:
            step = int(os.path.basename(model_path).split('_')[-1][0:-suffix_len])
            model_file_dict[step] = model_path
        sorted_tuples = sorted(model_file_dict.items())
        unused_tuples = sorted_tuples[0:-max_to_keep]
        for _, model_path in unused_tuples:
            os.remove(model_path)


def get_last_checkpoint(model_dir, suffix='t7'):
    model_filenames = glob.glob(os.path.join(model_dir, '*.{}'.format(suffix)))
    print(model_dir)

    model_file_dict = dict()
    suffix_len = len(suffix) + 1
    for model_filename in model_filenames:
        step = int(os.path.basename(model_filename).split('_')[-1][0:-suffix_len])
        model_file_dict[step] = model_filename
    sorted_tuples = sorted(model_file_dict.items())
    print(sorted_tuples)
    last_checkpoint = sorted_tuples[-1]
    return last_checkpoint[1]


def convert_length_to_mask(lengths, max_len=None):
    if max_len is None:
        max_len = lengths.max().item()
    mask = torch.arange(max_len, device=lengths.device).expand(lengths.size()[0], max_len) < lengths.unsqueeze(1)
    mask = mask.float()
    return mask


def calculate_iou_accuracy(ious, threshold):
    total_size = float(len(ious))
    count = 0
    for iou in ious:
        if iou >= threshold:
            count += 1
    return float(count) / total_size * 100.0


def calculate_degrade_iou_accuracy(ious, threshold, a_ses):
    total_size = float(len(ious))
    s = 0
    for iou, a_se in zip(ious, a_ses):
        if iou >= threshold:
            s += (a_se[0] * a_se[1])
    return float(s) / total_size * 100.0


def calculate_iou(i0, i1):
    if i0[0] is None or i1[0] is None:
        if i0[0] is None and i0[1] is None and i1[0] is None and i1[1] is None:
            return 1.0
        return 0.0
    union = (min(i0[0], i1[0]), max(i0[1], i1[1]))
    inter = (max(i0[0], i1[0]), min(i0[1], i1[1]))
    iou = 1.0 * (inter[1] - inter[0]) / (union[1] - union[0])
    return max(0.0, iou)


def calculate_acc(pre, gt):
    return pre & gt


def calculate_absolute_distance(i0, i1, duration):
    p = [item / duration for item in i0]
    g = [item / duration for item in i1]
    a_s = 1 - abs(p[0] - g[0])
    a_e = 1 - abs(p[1] - g[1])
    return a_s, a_e


def _binary_auroc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.size == 0 or y_true.sum() == 0 or y_true.sum() == y_true.size:
        return 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    y_score = y_score[order]
    distinct = np.where(np.diff(y_score))[0]
    thr_idx = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true)[thr_idx]
    fps = (1 + thr_idx) - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    fpr = fps / max(fps[-1], 1)
    tpr = tps / max(tps[-1], 1)
    return float(np.trapz(tpr, fpr))


def model_eval(model, data_loader, device, max_pos_len, threshold, mode='test', epoch=None, global_step=None, return_health=False):
    ious = []
    pos_only_ious = []
    acc_noans = []
    acc_hasans = []
    accs = []
    y_noans = []
    scores_comb, scores_srel, scores_smax = [], [], []
    scores_dust, scores_neg_cos = [], []

    with torch.no_grad():
        for idx, (records, vfeats, vfeat_lens, word_ids, char_ids) in tqdm(enumerate(data_loader), total=len(data_loader), desc='evaluate {}'.format(mode)):
            vfeats, vfeat_lens = vfeats.to(device), vfeat_lens.to(device)
            word_ids, char_ids = word_ids.to(device), char_ids.to(device)
            query_mask = (torch.zeros_like(word_ids) != word_ids).float().to(device)
            video_mask = convert_length_to_mask(vfeat_lens, max_len=max_pos_len).to(device)

            pos_start_logits, pos_end_logits, case_score, ot_out = model(
                word_ids, char_ids, vfeats, video_mask, query_mask, return_gdd_stats=True
            )
            start_indices, end_indices = model.extract_start_end_index_with_case_score(
                pos_start_logits, pos_end_logits, case_score, threshold
            )
            pos_s_only, pos_e_only = model.extract_start_end_index_with_case_score(
                pos_start_logits, pos_end_logits, torch.zeros_like(case_score), threshold=1.0
            )

            start_indices = start_indices.cpu().numpy()
            end_indices = end_indices.cpu().numpy()
            pos_s_only = pos_s_only.cpu().numpy()
            pos_e_only = pos_e_only.cpu().numpy()

            scores_comb.extend(case_score.cpu().numpy().tolist())
            scores_srel.extend(ot_out["s_rel"].cpu().numpy().tolist())
            scores_smax.extend(ot_out["s_max"].cpu().numpy().tolist())
            scores_dust.extend(ot_out["m_dust_bar"].cpu().numpy().tolist())
            scores_neg_cos.extend((-ot_out["s_fg_cos"]).cpu().numpy().tolist())

            for record, start_index, end_index, ps_i, pe_i in zip(records, start_indices, end_indices, pos_s_only, pos_e_only):
                if start_index == 0 or end_index == 0:
                    start_time, end_time = None, None
                    pre = True
                else:
                    start_time, end_time = index_to_time(start_index, end_index, record["v_len"], record["duration"])
                    pre = False

                iou = calculate_iou(i0=[start_time, end_time], i1=[record["s_time"], record["e_time"]])
                acc = 1.0 if pre == record["noanswer"] else 0.0
                y_noans.append(1 if record["noanswer"] else 0)
                if record["noanswer"]:
                    acc_noans.append(acc)
                else:
                    acc_hasans.append(acc)
                    pst, pet = index_to_time(ps_i, pe_i, record["v_len"], record["duration"])
                    pos_only_ious.append(calculate_iou(i0=[pst, pet], i1=[record["s_time"], record["e_time"]]))
                ious.append(iou)
                accs.append(acc)

    r1i3_ans = calculate_iou_accuracy(ious, threshold=0.3)
    r1i5_ans = calculate_iou_accuracy(ious, threshold=0.5)
    r1i7_ans = calculate_iou_accuracy(ious, threshold=0.7)
    mi_ans = float(np.mean(ious) * 100.0)
    mi_acc_ans = float(np.mean(acc_hasans) * 100.0) if acc_hasans else 0.0
    mi_acc_noans = float(np.mean(acc_noans) * 100.0) if acc_noans else 0.0
    mi_accs = float(np.mean(accs) * 100.0)

    y_arr = np.asarray(y_noans, dtype=np.int64)
    dust_arr = np.asarray(scores_dust, dtype=np.float64)
    pos_only_miou = float(np.mean(pos_only_ious) * 100.0) if pos_only_ious else 0.0
    health = {
        "pos_only_miou": pos_only_miou,
        "acc_has": mi_acc_ans,
        "acc_no": mi_acc_noans,
        "auc_comb": _binary_auroc(y_arr, scores_comb),
        "auc_srel": _binary_auroc(y_arr, scores_srel),
        "auc_smax": _binary_auroc(y_arr, scores_smax),
        "auc_dust": _binary_auroc(y_arr, dust_arr),
        "auc_cos": _binary_auroc(y_arr, scores_neg_cos),
        "pos_dust": float(dust_arr[y_arr == 0].mean()) if (y_arr == 0).any() else 0.0,
        "neg_dust": float(dust_arr[y_arr == 1].mean()) if (y_arr == 1).any() else 0.0,
    }

    score_str = "Epoch {}, Step {}:\n".format(epoch, global_step)
    score_str += "Rank@1, IoU_ans=0.3: {:.2f}\t".format(r1i3_ans)
    score_str += "Rank@1, IoU_ans=0.5: {:.2f}\t".format(r1i5_ans)
    score_str += "Rank@1, IoU_ans=0.7: {:.2f}\t".format(r1i7_ans)
    score_str += "mean IoU_ans: {:.2f}\n".format(mi_ans)
    score_str += "Noanswer Accuracy Rate: {:.2f}\n".format(mi_acc_noans)
    score_str += "Hasanswer Accuracy Rate: {:.2f}\n".format(mi_acc_ans)
    score_str += "ACC Rate: {:.2f}\n".format(mi_accs)
    score_str += (
        "Health | PosOnly-mIoU: {:.2f} | AUROC(comb/srel/smax/dust/cos): "
        "{:.4f}/{:.4f}/{:.4f}/{:.4f}/{:.4f} | m_dust(Pos/Neg): {:.3f}/{:.3f}\n"
    ).format(
        health["pos_only_miou"], health["auc_comb"], health["auc_srel"],
        health["auc_smax"], health["auc_dust"], health["auc_cos"],
        health["pos_dust"], health["neg_dust"],
    )

    if return_health:
        return r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str, health
    return r1i3_ans, r1i5_ans, r1i7_ans, mi_ans, mi_accs, score_str
