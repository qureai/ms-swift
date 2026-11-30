# Copyright (c) ModelScope Contributors. All rights reserved.
import math
import os
import time
from tqdm import tqdm
from transformers import trainer
from transformers.trainer_callback import (DefaultFlowCallback, PrinterCallback, ProgressCallback, TrainerControl,
                                           TrainerState)
from transformers.trainer_utils import IntervalStrategy, has_length

from swift.utils import append_to_jsonl, format_time, get_logger, get_max_reserved_memory, is_pai_training_job
from .arguments import TrainingArguments

logger = get_logger()


def add_train_message(logs, state, start_time, start_step) -> None:
    logs['global_step/max_steps'] = f'{state.global_step}/{state.max_steps}'
    elapsed = time.time() - start_time
    logs['elapsed_time'] = format_time(elapsed)
    n_steps = state.global_step - start_step
    train_speed = elapsed / n_steps if n_steps > 0 else 0.0
    logs['remaining_time'] = format_time((state.max_steps - state.global_step) * train_speed)
    for k, v in logs.items():
        if isinstance(v, float):
            logs[k] = round(logs[k], 8)
    state.max_memory = max(getattr(state, 'max_memory', 0), get_max_reserved_memory())
    if state.max_memory:
        logs['memory(GiB)'] = round(state.max_memory, 2)
    logs['train_speed(s/it)'] = round(train_speed, 6)


class ProgressCallbackNew(ProgressCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.training_bar = tqdm(desc='Train', total=state.max_steps, dynamic_ncols=True)
        self.start_step = state.global_step
        self.current_step = 0
        self.start_time = time.time()

    def on_prediction_step(self, args, state: TrainerState, control, eval_dataloader=None, **kwargs):
        if state.is_world_process_zero and has_length(eval_dataloader):
            if self.prediction_bar is None:
                if self.training_bar is not None:
                    self.training_bar.fp.write('\n')
                self.prediction_bar = tqdm(
                    desc='Val', total=len(eval_dataloader), leave=True, dynamic_ncols=True, position=0)
            self.prediction_bar.update()

    def on_log(self, args: TrainingArguments, state: TrainerState, control, logs=None, **kwargs):
        add_train_message(logs, state, self.start_time, self.start_step)
        if not is_pai_training_job() and state.is_world_process_zero:
            jsonl_path = os.path.join(args.output_dir, 'logging.jsonl')
            append_to_jsonl(jsonl_path, logs)
            self._tb_extras(args, state, logs)
        super().on_log(args, state, control, logs, **kwargs)
        if state.is_world_process_zero and self.training_bar is not None:
            self.training_bar.refresh()


    # add_train_message runs AFTER HF's TensorBoardCallback has written this log dict, so the numeric fields it adds
    # (memory(GiB), train_speed(s/it)) would reach logging.jsonl but never TensorBoard. Write them here with the
    # same `rewrite_logs` naming (train/<key>) and step, into the same logging_dir (TensorBoard merges event files).
    _TB_EXTRA_KEYS = ('memory(GiB)', 'train_speed(s/it)')

    def _tb_extras(self, args, state, logs):
        report_to = args.report_to if isinstance(args.report_to, (list, tuple)) else [args.report_to]
        if 'tensorboard' not in (report_to or []) and 'all' not in (report_to or []):
            return
        # training-step rows only: eval rows and the end-of-train summary row carry their own speed/memory at the
        # SAME step, which would overwrite the training value under the same train/<key> tag
        if any(k.startswith('eval_') for k in logs) or 'train_runtime' in logs:
            return
        try:
            if getattr(self, '_tb_writer', None) is None:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=self._tb_dir(args))
            wrote = False
            for k in self._TB_EXTRA_KEYS:
                v = logs.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self._tb_writer.add_scalar(f'train/{k}', v, state.global_step)
                    wrote = True
            if wrote:
                self._tb_writer.flush()
        except Exception as e:  # noqa: BLE001 -- monitoring must never break training
            logger.warning(f'tensorboard extras logging failed: {e}')

    def _tb_dir(self, args):
        """The directory HF's TensorBoardCallback writes to: $TENSORBOARD_LOGGING_DIR, else the newest
        <output_dir>/runs/<datetime>_<host> it created at train begin (fallback: a fresh one of that form)."""
        env = os.getenv('TENSORBOARD_LOGGING_DIR')
        if env:
            return os.path.expanduser(env)
        import glob
        cands = [d for d in glob.glob(os.path.join(args.output_dir, 'runs', '*')) if os.path.isdir(d)
                 and os.path.getmtime(d) >= getattr(self, 'start_time', 0) - 600]
        if cands:
            return max(cands, key=os.path.getmtime)
        from transformers.integrations.integration_utils import default_logdir
        return os.path.join(args.output_dir, default_logdir())

    def on_train_end(self, args, state, control, **kwargs):
        if getattr(self, '_tb_writer', None) is not None:
            self._tb_writer.close()
            self._tb_writer = None
        return super().on_train_end(args, state, control, **kwargs)


class DefaultFlowCallbackNew(DefaultFlowCallback):

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control = super().on_step_end(args, state, control, **kwargs)
        # save the last ckpt
        evaluation_strategy = args.eval_strategy if hasattr(args, 'eval_strategy') else args.evaluation_strategy
        if state.global_step == state.max_steps:
            if evaluation_strategy != IntervalStrategy.NO:
                control.should_evaluate = True
            if args.save_strategy != IntervalStrategy.NO:
                control.should_save = True
        return control

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control = super().on_epoch_end(args, state, control, **kwargs)
        evaluation_strategy = args.eval_strategy if hasattr(args, 'eval_strategy') else args.evaluation_strategy
        if args.max_epochs is not None and args.max_epochs <= math.ceil(state.epoch):
            logger.info('Training has reached `max_epochs`. The model will be saved and the training will be exited.')
            if evaluation_strategy != IntervalStrategy.NO:
                control.should_evaluate = True
            if args.save_strategy != IntervalStrategy.NO:
                control.should_save = True
            control.should_training_stop = True
        return control


class PrinterCallbackNew(PrinterCallback):

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        self.start_step = state.global_step
        return super().on_train_begin(args, state, control, **kwargs)

    def on_log(self, args, state, control, logs=None, **kwargs):
        add_train_message(logs, state, self.start_time, self.start_step)
        if not is_pai_training_job() and state.is_world_process_zero:
            jsonl_path = os.path.join(args.output_dir, 'logging.jsonl')
            append_to_jsonl(jsonl_path, logs)

        _ = logs.pop('total_flos', None)
        if state.is_world_process_zero:
            print(logs, flush=True)


# monkey patching
trainer.DEFAULT_PROGRESS_CALLBACK = ProgressCallbackNew
trainer.DEFAULT_CALLBACKS = [DefaultFlowCallbackNew]
trainer.PrinterCallback = PrinterCallbackNew
