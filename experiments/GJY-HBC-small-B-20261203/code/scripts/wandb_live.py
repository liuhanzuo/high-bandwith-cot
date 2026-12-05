"""Optional live W&B logging for training jobs (credentials from ~/.netrc). No-op without a project."""


class Live:
    def __init__(self, project, name, group, config, job_type):
        self.run = None
        if project:
            try:
                import wandb
                self.run = wandb.init(project=project, name=name, group=group, job_type=job_type, config=config)
            except Exception as error:  # never let logging kill a training job
                print(f"wandb disabled: {type(error).__name__}: {error}", flush=True)
                self.run = None

    def log(self, row, step=None):
        if self.run is not None:
            try:
                self.run.log(row, step=step)
            except Exception as error:
                print(f"wandb log failed: {error}", flush=True)

    def final(self, k, prefix, metrics):
        """Final evaluation into history with K as x-axis (so workspace line panels show it)."""
        if self.run is None:
            return
        try:
            self.run.define_metric("K")
            self.run.define_metric(f"{prefix}/*", step_metric="K")
            self.run.log({"K": k, **{f"{prefix}/{key}": value for key, value in metrics.items()}})
        except Exception as error:
            print(f"wandb final log failed: {error}", flush=True)

    def summary(self, values):
        if self.run is not None:
            self.run.summary.update(values)

    def finish(self):
        if self.run is not None:
            self.run.finish()
