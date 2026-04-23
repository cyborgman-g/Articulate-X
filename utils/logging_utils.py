import os
import json
import time
import logging


class Logger:
    def __init__(self, cfg, rank=0):
        self.rank = rank
        log_cfg = cfg.get("logging", {})
        self.log_interval = log_cfg.get("log_interval", 50)
        self.audio_log_interval = log_cfg.get("audio_log_interval", 500)
        self.minibatch_stats_interval = int(log_cfg.get("minibatch_stats_interval", 20))

        if rank != 0:
            return

        log_dir = os.path.join(
            log_cfg.get("log_dir", "./runs"),
            log_cfg.get("experiment_name", "articulatex"),
        )
        os.makedirs(log_dir, exist_ok=True)

        self.metrics_path = os.path.join(log_dir, "metrics.jsonl")
        self.metrics_file = open(self.metrics_path, "a", encoding="utf-8")

        self.logger = logging.getLogger("ArticulateX")
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()
        self.logger.propagate = False

        fmt = logging.Formatter(
            "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )

        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        self.logger.addHandler(ch)

        log_path = os.path.join(log_dir, "experiment.log")
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(fh)

        self.logger.info("=" * 60)
        self.logger.info(f"Training run (log append: {log_path})")
        self.logger.info(f"Metrics append: {self.metrics_path}")

    def should_log(self, step):
        return self.rank == 0 and step % self.log_interval == 0

    def should_log_audio(self, step):
        return self.rank == 0 and step % self.audio_log_interval == 0

    def log_scalar(self, tag, value, step):
        if self.rank != 0:
            return
        record = {"step": step, "tag": tag, "value": value, "ts": time.time()}
        self.metrics_file.write(json.dumps(record) + "\n")
        self.metrics_file.flush()

    def log_scalars(self, scalar_dict, step):
        if self.rank != 0:
            return
        record = {"step": step, **scalar_dict, "ts": time.time()}
        self.metrics_file.write(json.dumps(record) + "\n")
        self.metrics_file.flush()

    def log_event(self, event: dict):
        if self.rank != 0:
            return
        row = dict(event)
        row.setdefault("ts", time.time())
        self.metrics_file.write(json.dumps(row) + "\n")
        self.metrics_file.flush()

    def log_gradient_norms(self, model, step):
        if self.rank != 0:
            return 0.0
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        self.log_scalar("grad/total_norm", total_norm, step)
        return total_norm

    def log_learning_rate(self, optimizer, step):
        if self.rank != 0:
            return
        for i, pg in enumerate(optimizer.param_groups):
            self.log_scalar(f"lr/group_{i}", pg["lr"], step)

    def info(self, msg):
        if self.rank == 0:
            self.logger.info(msg)

    def close(self):
        if self.rank == 0 and hasattr(self, "metrics_file"):
            self.metrics_file.close()
