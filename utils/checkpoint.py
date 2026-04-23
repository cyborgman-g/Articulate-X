import os
import glob
import torch


class CheckpointManager:
    def __init__(self, cfg, rank=0):
        ckpt_cfg = cfg.get("checkpoint", {})
        self.save_dir = ckpt_cfg.get("save_dir", "./checkpoints")
        self.save_interval = ckpt_cfg.get("save_interval", 5000)
        self.keep_top_k = ckpt_cfg.get("keep_top_k", 5)
        self.rank = rank

        if rank == 0:
            os.makedirs(self.save_dir, exist_ok=True)

    @staticmethod
    def _unwrap_model(model):
        if hasattr(model, "module"):
            return model.module
        return model

    def save(
        self,
        model,
        optimizer,
        scheduler,
        scaler,
        ema,
        epoch,
        global_step,
        val_loss,
        best_val_loss,
        is_best=False,
    ):
        if self.rank != 0:
            return

        raw_model = self._unwrap_model(model)

        state = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict() if scaler else None,
            "ema": ema.state_dict() if ema else None,
            "epoch": epoch,
            "global_step": global_step,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        }

        path = os.path.join(self.save_dir, f"checkpoint_step{global_step}.pt")
        torch.save(state, path)

        if is_best:
            best_path = os.path.join(self.save_dir, "best_checkpoint.pt")
            torch.save(state, best_path)

        latest_path = os.path.join(self.save_dir, "latest_checkpoint.pt")
        torch.save(state, latest_path)
        self._prune_checkpoints()

    def _prune_checkpoints(self):
        pattern = os.path.join(self.save_dir, "checkpoint_step*.pt")
        files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
        for old_ckpt in files[self.keep_top_k :]:
            os.remove(old_ckpt)

    def load(self, path, model, optimizer=None, scheduler=None, scaler=None, ema=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        raw_model = self._unwrap_model(model)
        raw_model.load_state_dict(checkpoint["model"])

        if optimizer and "optimizer" in checkpoint and checkpoint["optimizer"]:
            optimizer.load_state_dict(checkpoint["optimizer"])

        if scheduler and "scheduler" in checkpoint and checkpoint["scheduler"]:
            scheduler.load_state_dict(checkpoint["scheduler"])

        if scaler and "scaler" in checkpoint and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])

        if ema and "ema" in checkpoint and checkpoint["ema"]:
            ema.load_state_dict(checkpoint["ema"])

        epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        return epoch, global_step, best_val_loss

    def get_resume_path(self, cfg):
        explicit = cfg.get("checkpoint", {}).get("resume")
        if explicit and os.path.isfile(explicit):
            return explicit

        latest = os.path.join(self.save_dir, "latest_checkpoint.pt")
        if os.path.isfile(latest):
            return latest

        return None
