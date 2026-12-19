import os
import sys
import gc
import time
import shlex
import argparse
import datetime
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main as main_mod
from model.model import RaTSG, build_optimizer_and_scheduler
from model.gdd_ot import sample_negative_indices_v2
from util.data_util import load_video_features, save_json
from util.data_gen_light import gen_or_load_dataset
from util.data_loader_light_t7 import Dataset, train_collate_fn, get_test_loader
from util.runner_utils_light_t7 import (
    set_th_config,
    convert_length_to_mask,
    filter_checkpoints,
    get_last_checkpoint,
    build_val_group_split,
    collect_v2_eval_outputs,
    evaluate_v2_epoch_with_split,
    format_v2_report,
    save_calibrator_bundle,
    model_eval,
)


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _parse_spec(spec_str):
    parts = spec_str.split(":", 4)
    if len(parts) < 4:
        raise ValueError(f"Invalid spec '{spec_str}'; expected tag:variant:seed:model_name[:extra_flags]")
    tag, variant, seed_s, model_name = parts[:4]
    extra = shlex.split(parts[4]) if len(parts) == 5 and parts[4].strip() else []
    return {
        "tag": tag,
        "variant": variant,
        "seed": int(seed_s),
        "model_name": model_name,
        "extra": extra,
    }


def _should_eval_epoch(ep, total_epochs, task_norm, max_epochs_cap=0):
    if ep == 1 or ep >= total_epochs or (max_epochs_cap > 0 and ep >= max_epochs_cap):
        return True
    if total_epochs <= 35:
        return ep in (10, 14, 16, 18) or (ep >= 20 and ep % 2 == 0)
    if total_epochs <= 65:
        return ep in (10, 20, 30) or (ep > 30 and ep % 3 == 0)
    if task_norm == "charades_RF":
        return ep in (10, 20, 30, 40) or (ep >= 42 and ep % 2 == 0)
    return ep in (10, 20, 30, 40, 44, 48, 52, 56, 60) or (ep >= 62 and ep % 2 == 0)


def _build_job_configs(
    task_norm,
    spec,
    base_model_dir_override=None,
    epochs_override=None,
    tb_root_override=None,
    batch_size_override=None,
):
    if task_norm == "charades_RF":
        val_name = "charades_sta_val2.0.json"
        test_name = "charades_sta_test2.0.json"
        epochs = epochs_override if epochs_override is not None else 100
        mdir = base_model_dir_override or "checkpoints_v2/charades_rf"
        extra_data = []
    else:
        val_name = "activitynet_val2.0.json"
        test_name = "activitynet_test2.0.json"
        epochs = epochs_override if epochs_override is not None else 150
        mdir = base_model_dir_override or "checkpoints_v2/activitynet_rf"
        extra_data = ["--video_feature_dim", "500"]

    bs = int(batch_size_override) if batch_size_override is not None else 16
    argv = [
        "--model_version", "v2",
        "--v2_variant", spec["variant"],
        "--task", task_norm,
        "--save_dir", "datasets",
        "--model_dir", mdir,
        "--model_name", spec["model_name"],
        "--val_name", val_name,
        "--test_name", test_name,
        "--batch_size", str(bs),
        "--epochs", str(epochs),
        "--seed", str(spec["seed"]),
        "--mode", "train",
        "--gpu_idx", "0",
    ] + extra_data + spec["extra"]

    parser = main_mod.build_parser()
    explicit_cli = main_mod.get_explicit_cli_args(parser, argv=argv)
    cfg = parser.parse_args(argv)
    cfg = main_mod.resolve_v2_configs(cfg, explicit_args=explicit_cli)
    cfg._tb_root = tb_root_override or "tensorboard_v2"
    return cfg


class JobState:
    def __init__(
        self,
        spec,
        task_norm,
        dataset,
        train_dataset,
        train_set_obj,
        shared_tables,
        device,
        base_model_dir_override=None,
        epochs_override=None,
        tb_root_override=None,
        log_dir="logs_v2",
        batch_size_override=None,
        early_stop_patience=24,
        early_stop_min_ep=None,
        tb_log_every=200,
        grad_diag_every=2000,
        max_epochs_cap=0,
    ):
        self.spec = spec
        self.tag = spec["tag"]
        self.variant = spec["variant"]
        self.task_norm = task_norm
        self.configs = _build_job_configs(
            task_norm,
            spec,
            base_model_dir_override=base_model_dir_override,
            epochs_override=epochs_override,
            tb_root_override=tb_root_override,
            batch_size_override=batch_size_override,
        )
        self.configs.char_size = dataset["n_chars"]
        self.configs.word_size = dataset["n_words"]

        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"{self.tag}.log")
        self.log_file = open(self.log_path, "a", encoding="utf-8", buffering=1)

        gen = torch.Generator()
        gen.manual_seed(self.configs.seed)
        self.train_loader = torch.utils.data.DataLoader(
            dataset=train_set_obj,
            batch_size=self.configs.batch_size,
            shuffle=True,
            drop_last=True,
            generator=gen,
            collate_fn=lambda data, mpl=self.configs.max_pos_len, mdl=self.configs.max_desc_len: train_collate_fn(
                data, max_pos_length=mpl, max_desc_length=mdl
            ),
        )
        self.num_train_batches = len(self.train_loader)
        self.configs.num_train_steps = self.num_train_batches * self.configs.epochs

        run_tag = "_".join([self.configs.model_name, self.configs.task, self.configs.fv, str(self.configs.max_pos_len)])
        if self.configs.suffix is not None:
            run_tag = run_tag + "_" + self.configs.suffix
        self.run_tag = run_tag

        base_model_dir = main_mod.resolve_v2_base_dir(self.configs.model_dir, self.configs.model_version)
        home_dir = os.path.join(base_model_dir, run_tag)
        self.model_dir = os.path.join(home_dir, "model")
        os.makedirs(self.model_dir, exist_ok=True)

        configs_to_save = dict(vars(self.configs))
        configs_to_save.pop("_tb_root", None)
        configs_to_save["resolved_model_dir"] = base_model_dir
        save_json(configs_to_save, os.path.join(self.model_dir, "configs.json"), sort_keys=True, save_pretty=True)

        self.tbwriter = SummaryWriter(os.path.join(self.configs._tb_root, run_tag))
        self.score_writer = open(os.path.join(self.model_dir, "eval_results.txt"), mode="w", encoding="utf-8")

        set_th_config(self.configs.seed)
        self.model = RaTSG(configs=self.configs, word_vectors=dataset["word_vector"]).to(device)
        if self.configs.init_from_ckpt is not None:
            main_mod._load_init_ckpt(self.model, self.configs.init_from_ckpt, device)
            if self.configs.freeze_backbone:
                self.model.apply_freeze_backbone()
        self.optimizer, self.scheduler = build_optimizer_and_scheduler(self.model, configs=self.configs)
        self.split_manifest = build_val_group_split(dataset["val_set"], cal_ratio=0.5, seed=self.configs.seed)
        self.stream = torch.cuda.Stream(device=device)

        self.known_pos_vids_by_query, self.known_pos_spans, self.train_word_df, self.total_train_queries = shared_tables
        self.device = device
        self.epoch = 0
        self.step_in_epoch = 0
        self.global_step = 0
        self.best_key = None
        self.best_bundle = None
        self.best_ep = 0
        self.best_3way_key = None
        self.best_3way_bundle = None
        self.best_3way_ep = 0
        self.max_epochs_cap = max(0, int(max_epochs_cap))
        self.early_stop_patience = max(0, int(early_stop_patience))
        if early_stop_min_ep is not None:
            self.early_stop_min_ep = int(early_stop_min_ep)
        elif self.configs.epochs <= 35:
            self.early_stop_min_ep = 0
        elif task_norm == "charades_RF":
            self.early_stop_min_ep = 52
        else:
            self.early_stop_min_ep = 76
        self.tb_log_every = max(1, int(tb_log_every))
        self.grad_diag_every = int(grad_diag_every)
        self.clip_count = 0
        self.epoch_start_t = time.time()
        self.train_iter = iter(self.train_loader)
        self.done = False

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.log(
            f"=== [{_now()}] START {self.tag} (task={self.configs.task}, variant={self.variant}, "
            f"seed={self.configs.seed}, bs={self.configs.batch_size}, epochs={self.configs.epochs}, "
            f"model={self.configs.model_name}, multi_stream=True) ==="
        )
        self.log(
            f"[v2 train] variant={self.configs.v2_variant} ot_mode={self.model.ot_mode} bilstm={self.model.bilstm_decoder} "
            f"freeze_backbone={self.configs.freeze_backbone} beta_max={getattr(self.model, 'ot_loc_beta_max', 4.0)} "
            f"params(total={total_params:,}, trainable={trainable_params:,})"
        )

    def log(self, msg):
        self.log_file.write(msg + "\n")
        self.log_file.flush()

    def step_once(self):
        if self.done:
            return
        try:
            data = next(self.train_iter)
        except StopIteration:
            self.epoch += 1
            self.step_in_epoch = 0
            if self.epoch >= self.configs.epochs or (self.max_epochs_cap > 0 and self.epoch >= self.max_epochs_cap):
                self.done = True
                return
            self.epoch_start_t = time.time()
            self.train_iter = iter(self.train_loader)
            data = next(self.train_iter)

        self.model.train()
        self.global_step += 1
        self.step_in_epoch += 1

        records, vfeats, vfeat_lens, word_ids, char_ids, s_labels, e_labels, f_labels, h_labels = data
        with torch.cuda.stream(self.stream):
            vfeats = vfeats.to(self.device, non_blocking=True)
            vfeat_lens = vfeat_lens.to(self.device, non_blocking=True)
            word_ids = word_ids.to(self.device, non_blocking=True)
            char_ids = char_ids.to(self.device, non_blocking=True)
            s_labels = s_labels.to(self.device, non_blocking=True)
            e_labels = e_labels.to(self.device, non_blocking=True)
            f_labels = f_labels.to(self.device, non_blocking=True)
            h_labels = h_labels.to(self.device, non_blocking=True)

            query_mask = (torch.zeros_like(word_ids) != word_ids).float()
            video_mask = convert_length_to_mask(vfeat_lens, max_len=self.configs.max_pos_len).to(self.device)

            ot_scale = main_mod.compute_ot_curriculum_scale(
                global_step=self.global_step,
                num_train_steps=self.configs.num_train_steps,
                freeze_backbone=self.configs.freeze_backbone,
                use_ot_v2=self.model.use_ot_v2,
            )

            neg_idx, pair_weights, neg_stats = sample_negative_indices_v2(
                records=records,
                raw_vfeats=vfeats,
                v_mask=video_mask,
                known_pos_vids_by_query=self.known_pos_vids_by_query,
                train_word_df=self.train_word_df,
                total_train_queries=self.total_train_queries,
            )
            batch_known_spans = [
                self.known_pos_spans.get((str(r.get("vid", "")), tuple(r.get("words", []))))
                for r in records
            ]

            losses = self.model(
                word_ids, char_ids, vfeats, video_mask, query_mask,
                s_labels, e_labels, f_labels, h_labels,
                is_train=True,
                ot_scale=ot_scale,
                neg_idx=neg_idx,
                pair_weights=pair_weights,
                known_pos_spans=batch_known_spans,
                records=records,
            )

            weighted_terms = [
                ("ce", self.model.lambda_ce * losses["ce_loss"]),
                ("bf", self.model.lambda_bf * losses["bf_loss"]),
                ("rel", self.model.lambda_rel * losses["rel_loss"]),
                ("iou", self.model.lambda_iou * losses["iou_loss"]),
                ("rank", ot_scale * self.model.lambda_rank * losses["rank_loss"]),
                ("support", ot_scale * self.model.lambda_support * losses["support_loss"]),
                ("pair", ot_scale * self.model.lambda_pair * losses["pair_loss"]),
            ]
            total_loss = sum(val for _, val in weighted_terms)

            do_tb = (self.global_step == 1 or self.global_step % self.tb_log_every == 0)
            do_diag = (self.grad_diag_every > 0 and (self.global_step == 1 or self.global_step % self.grad_diag_every == 0))
            if do_tb:
                self.tbwriter.add_scalar("Train_l/ce_loss", losses["ce_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/bf_loss", losses["bf_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/rel_loss", losses["rel_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/iou_loss", losses["iou_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/rank_loss", losses["rank_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/support_loss", losses["support_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/pair_loss", losses["pair_loss"].item(), self.global_step)
                self.tbwriter.add_scalar("Train_l/loss_Total", total_loss.item(), self.global_step)
                self.tbwriter.add_scalar("Train_v2/ot_scale", ot_scale, self.global_step)
                if self.model.ot_loc_beta is not None:
                    bmax = getattr(self.model, "ot_loc_beta_max", 4.0)
                    self.tbwriter.add_scalar("Train_v2/ot_loc_beta", self.model.ot_loc_beta.clamp(0.0, bmax).item(), self.global_step)
                if self.model.gdd_ot_v2 is not None:
                    self.tbwriter.add_scalar("Train_v2/dustbin_bias", self.model.gdd_ot_v2.dustbin_bias.item(), self.global_step)
                if neg_stats is not None:
                    self.tbwriter.add_scalar("Train_v2/neg_overlap_hit_rate", neg_stats["overlap_hit_rate"], self.global_step)
                    self.tbwriter.add_scalar("Train_v2/neg_mean_pair_weight", neg_stats["mean_pair_weight"], self.global_step)

            if do_diag:
                main_mod.log_gradient_diagnostics(self.tbwriter, self.global_step, self.model, weighted_terms)

            self.optimizer.zero_grad()
            if total_loss.requires_grad:
                total_loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.configs.clip_norm)
                if do_tb and float(grad_norm) > self.configs.clip_norm:
                    self.clip_count += 1
            self.optimizer.step()
            if self.model.ot_loc_beta is not None:
                with torch.no_grad():
                    self.model.ot_loc_beta.data.clamp_(0.0, getattr(self.model, "ot_loc_beta_max", 4.0))
            self.scheduler.step()
            if do_tb:
                self.tbwriter.add_scalar("Train_v2/grad_clip_rate", float(self.clip_count) / float(self.global_step), self.global_step)

        if self.step_in_epoch == 1 or self.step_in_epoch % 250 == 0 or self.step_in_epoch == self.num_train_batches:
            elapsed = max(time.time() - self.epoch_start_t, 1e-6)
            pct = int(100.0 * self.step_in_epoch / self.num_train_batches)
            rate = self.step_in_epoch / elapsed
            self.log(
                f"Epoch {self.epoch + 1:3d} / {self.configs.epochs:3d}: {pct:3d}%| "
                f"{self.step_in_epoch}/{self.num_train_batches} [{elapsed:.0f}s, {rate:.2f}it/s]"
            )

    def _build_bundle_dict(self, ckpt_path, cal_mode, best_thr_row, sel_score, cals):
        return {
            "model_version": "v2",
            "model_tag": self.run_tag,
            "ckpt_path": ckpt_path,
            "ckpt_epoch": int(self.epoch + 1),
            "ckpt_step": int(self.global_step),
            "calibrator_mode": cal_mode,
            "t_B": float(best_thr_row["threshold"]),
            "selection_score": float(sel_score),
            "select_metrics": best_thr_row,
            "calibrators": {
                "two_way": cals["two_way"],
                "three_way": cals["three_way"],
            } if cals is not None else {},
            "split_manifest": {
                "seed": self.split_manifest["seed"],
                "cal_ratio": self.split_manifest["cal_ratio"],
                "n_folds": self.split_manifest["n_folds"],
                "cal_indices": self.split_manifest["cal_indices"],
                "select_indices": self.split_manifest["select_indices"],
                "stats": self.split_manifest["stats"],
            },
            "configs": {k: v for k, v in vars(self.configs).items() if not k.startswith("_")},
        }

    def maybe_eval_epoch_end(self, val_loader):
        if self.done or self.step_in_epoch < self.num_train_batches:
            return False

        ep_num = self.epoch + 1
        if not _should_eval_epoch(ep_num, self.configs.epochs, self.task_norm, self.max_epochs_cap):
            if ep_num >= self.configs.epochs or (self.max_epochs_cap > 0 and ep_num >= self.max_epochs_cap):
                self.done = True
                return True
            return False

        self.stream.synchronize()
        self.model.eval()
        cache = collect_v2_eval_outputs(
            model=self.model,
            data_loader=val_loader,
            device=self.device,
            max_pos_len=self.configs.max_pos_len,
            mode="val",
            compute_stress_tests=False,
            known_pos_spans=self.known_pos_spans,
        )
        select_eval, best_thr_row, cals = evaluate_v2_epoch_with_split(
            cache, self.split_manifest, calibrator_mode=self.configs.calibrator_mode
        )
        sel_score = float(select_eval["diagnostics"]["joint"]["selection_score"])
        best_t_b = float(best_thr_row["threshold"])
        score_str = format_v2_report(
            select_eval, epoch=ep_num, global_step=self.global_step, tag=f"v2-{self.configs.v2_variant}"
        )
        self.log("\n" + score_str.rstrip("\n"))

        self.tbwriter.add_scalar("Val_v2/selection_score", sel_score, self.global_step)
        self.tbwriter.add_scalar("Val_v2/miou", select_eval["miou"], self.global_step)
        self.tbwriter.add_scalar("Val_v2/acc", select_eval["acc"], self.global_step)
        self.tbwriter.add_scalar("Val_v2/t_B", best_t_b, self.global_step)
        self.tbwriter.add_scalar("Val_v2/pos_only_miou", select_eval["health"]["pos_only_miou"], self.global_step)

        self.score_writer.write(score_str)
        self.score_writer.flush()

        cand_key = (-round(sel_score, 9), ep_num, self.global_step, abs(best_t_b - 0.5), best_t_b)
        if self.best_key is None or cand_key < self.best_key:
            self.best_key = cand_key
            self.best_ep = ep_num
            ckpt_path = os.path.join(self.model_dir, "{}_{}.t7".format(self.configs.model_name, self.global_step))
            torch.save(self.model.state_dict(), ckpt_path)
            filter_checkpoints(self.model_dir, suffix="t7", max_to_keep=2)
            bundle = self._build_bundle_dict(ckpt_path, self.configs.calibrator_mode, best_thr_row, sel_score, cals)
            save_calibrator_bundle(os.path.join(self.model_dir, "calibrator_bundle.json"), bundle)
            self.best_bundle = bundle

        if self.model.use_ot_v2 and cals is not None:
            sel3_eval, best3_row, cals3 = evaluate_v2_epoch_with_split(
                cache, self.split_manifest, calibrator_mode="three_way"
            )
            sel3_score = float(sel3_eval["diagnostics"]["joint"]["selection_score"])
            t3_b = float(best3_row["threshold"])
            self.tbwriter.add_scalar("Val_v2/selection_score_3way", sel3_score, self.global_step)
            cand3_key = (-round(sel3_score, 9), ep_num, self.global_step, abs(t3_b - 0.5), t3_b)
            if self.best_3way_key is None or cand3_key < self.best_3way_key:
                self.best_3way_key = cand3_key
                self.best_3way_ep = ep_num
                ckpt3_path = os.path.join(self.model_dir, f"{self.configs.model_name}_best3way.ckpt3")
                torch.save(self.model.state_dict(), ckpt3_path)
                bundle3 = self._build_bundle_dict(ckpt3_path, "three_way", best3_row, sel3_score, cals3)
                save_calibrator_bundle(os.path.join(self.model_dir, "calibrator_bundle_3way.json"), bundle3)
                self.best_3way_bundle = bundle3

        if (
            self.early_stop_patience > 0
            and ep_num >= self.early_stop_min_ep
            and (ep_num - max(self.best_ep, self.best_3way_ep)) >= self.early_stop_patience
        ):
            self.log(
                f"=== [{_now()}] EARLY STOP {self.tag} at ep={ep_num} "
                f"(best_ep={self.best_ep}, best_3way_ep={self.best_3way_ep}, patience={self.early_stop_patience}) ==="
            )
            self.done = True
            return True

        if ep_num >= self.configs.epochs or (self.max_epochs_cap > 0 and ep_num >= self.max_epochs_cap):
            if self.max_epochs_cap > 0 and ep_num >= self.max_epochs_cap and ep_num < self.configs.epochs:
                self.log(f"=== [{_now()}] CAP STOP {self.tag} at ep={ep_num} (best_ep={self.best_ep}, best_3way_ep={self.best_3way_ep}) ===")
            self.done = True
            return True
        return False

    def finalize_and_test(self, test_loader, ref_thr):
        self.stream.synchronize()
        self.score_writer.close()
        self.tbwriter.close()

        self.log(f"=== [{_now()}] TRAIN DONE {self.tag}, STARTING EVAL ===")
        bundle = self.best_bundle
        ckpt_path = bundle["ckpt_path"] if (bundle is not None and os.path.exists(bundle["ckpt_path"])) else get_last_checkpoint(self.model_dir, suffix="t7")
        self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        self.model.eval()
        eval_thr = float(bundle.get("t_B", self.configs.threshold)) if bundle is not None else self.configs.threshold

        def _run_test(thr_val, cal_mode, bdl, header):
            self.log(header)
            r1i3, r1i5, r1i7, mi, acc, score_str, health, _ = model_eval(
                model=self.model,
                data_loader=test_loader,
                device=self.device,
                max_pos_len=self.configs.max_pos_len,
                threshold=thr_val,
                mode="test",
                epoch=bdl.get("ckpt_epoch") if bdl else None,
                global_step=bdl.get("ckpt_step") if bdl else None,
                return_health=True,
                model_version="v2",
                calibrator_bundle=bdl,
                calibrator_mode=cal_mode,
                return_diagnostics=True,
                compute_stress_tests=True,
                train_word_df=self.train_word_df,
                total_train_queries=self.total_train_queries,
                known_pos_spans=self.known_pos_spans,
            )
            self.log(f"Rank@1, IoU_ans=0.3:\t{r1i3:.2f}")
            self.log(f"Rank@1, IoU_ans=0.5:\t{r1i5:.2f}")
            self.log(f"Rank@1, IoU_ans=0.7:\t{r1i7:.2f}")
            self.log(f"{'mean IoU_ans'.ljust(15)}:\t{mi:.2f}")
            self.log(f"acc:\t{acc:.2f} (Has: {health['acc_has']:.2f}, No: {health['acc_no']:.2f})")
            self.log(score_str.rstrip("\n"))

        _run_test(
            eval_thr,
            self.configs.calibrator_mode,
            bundle,
            f"=== [v2 Eval Primary: Frozen t_B] task={self.configs.task} model={self.configs.model_name} ===",
        )
        _run_test(
            ref_thr,
            self.configs.calibrator_mode,
            bundle,
            f"=== [v2 Eval Reference: Fixed thr={ref_thr}] task={self.configs.task} model={self.configs.model_name} ===",
        )

        if self.model.use_ot_v2 and self.best_3way_bundle is not None:
            b3 = self.best_3way_bundle
            if os.path.exists(b3["ckpt_path"]):
                self.model.load_state_dict(torch.load(b3["ckpt_path"], map_location=self.device))
                self.model.eval()
            t3 = float(b3.get("t_B", self.configs.threshold))
            _run_test(
                t3,
                "three_way",
                b3,
                f"=== [v2 Eval Primary: Frozen t_B (three_way)] task={self.configs.task} model={self.configs.model_name} ===",
            )
            _run_test(
                ref_thr,
                "three_way",
                b3,
                f"=== [v2 Eval Reference: Fixed thr={ref_thr} (three_way)] task={self.configs.task} model={self.configs.model_name} ===",
            )

        self.log(f"=== [{_now()}] ALL DONE {self.tag} ===")
        self.log_file.close()

        del self.optimizer, self.scheduler, self.model, self.train_loader, self.train_iter
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["charades_RF", "activitynet_RF"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--specs", nargs="+", required=True)
    p.add_argument("--epochs_override", type=int, default=None)
    p.add_argument("--batch_size_override", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--early_stop_patience", type=int, default=24)
    p.add_argument("--early_stop_min_ep", type=int, default=None)
    p.add_argument("--max_epochs_cap", type=int, default=0)
    p.add_argument("--tb_log_every", type=int, default=200)
    p.add_argument("--grad_diag_every", type=int, default=2000)
    p.add_argument("--skip_done", action="store_true")
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--model_dir_override", type=str, default=None)
    p.add_argument("--tb_root_override", type=str, default=None)
    p.add_argument("--log_dir", type=str, default="logs_v2")
    args = p.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.set_num_threads(1)

    parsed_specs = [_parse_spec(s) for s in args.specs]
    if args.skip_done:
        kept = []
        for sp in parsed_specs:
            lp = os.path.join(args.log_dir, f"{sp['tag']}.log")
            if os.path.exists(lp) and "ALL DONE" in open(lp, "r", encoding="utf-8", errors="ignore").read():
                print(f"[v2_multi_train] Skipping already ALL DONE: {sp['tag']}", flush=True)
                continue
            kept.append(sp)
        parsed_specs = kept
        if not parsed_specs:
            print("[v2_multi_train] All specs already ALL DONE.", flush=True)
            return

    base_cfg = _build_job_configs(
        args.task,
        parsed_specs[0],
        base_model_dir_override=args.model_dir_override,
        epochs_override=args.epochs_override,
        tb_root_override=args.tb_root_override,
        batch_size_override=args.batch_size_override,
    )
    dataset = gen_or_load_dataset(base_cfg)
    dataset_name = args.task.split("_")[0]
    visual_features = load_video_features(os.path.join("data", "features", dataset_name, base_cfg.fv), base_cfg.max_pos_len)
    train_dataset = dataset["train_set"]
    train_set_obj = Dataset(dataset=train_dataset, video_features=visual_features)
    val_loader = get_test_loader(
        dataset=dataset["val_set"],
        video_features=visual_features,
        configs=base_cfg,
        batch_size_override=args.eval_batch_size,
    )
    test_loader = get_test_loader(
        dataset=dataset["test_set"],
        video_features=visual_features,
        configs=base_cfg,
        batch_size_override=args.eval_batch_size,
    )
    shared_tables = main_mod.build_train_only_tables(train_dataset)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ref_thr = 0.5 if args.task == "charades_RF" else 0.4

    jobs = [
        JobState(
            spec=sp,
            task_norm=args.task,
            dataset=dataset,
            train_dataset=train_dataset,
            train_set_obj=train_set_obj,
            shared_tables=shared_tables,
            device=device,
            base_model_dir_override=args.model_dir_override,
            epochs_override=args.epochs_override,
            tb_root_override=args.tb_root_override,
            log_dir=args.log_dir,
            batch_size_override=args.batch_size_override,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_ep=args.early_stop_min_ep,
            tb_log_every=args.tb_log_every,
            grad_diag_every=args.grad_diag_every,
            max_epochs_cap=args.max_epochs_cap,
        )
        for sp in parsed_specs
    ]

    print(f"[v2_multi_train] Started {len(jobs)} concurrent models on physical GPU {args.gpu} ({args.task})", flush=True)
    active = list(jobs)
    step_count = 0
    while active:
        step_count += 1
        next_active = []
        for job in active:
            job.step_once()
            finished_now = job.maybe_eval_epoch_end(val_loader)
            if finished_now or job.done:
                job.finalize_and_test(test_loader, ref_thr=ref_thr)
            else:
                next_active.append(job)
        active = next_active
        if args.max_steps is not None and step_count >= args.max_steps:
            for job in active:
                job.log(f"[DRY RUN STOP at step {step_count}]")
                job.log_file.close()
            break

    print(f"[v2_multi_train] All {len(jobs)} jobs finished cleanly.", flush=True)


if __name__ == "__main__":
    main()
