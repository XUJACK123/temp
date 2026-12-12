"""Fudan-style supervised velocity history and independent actor/critic PPO."""
import torch
from torch import nn
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel

OBS_DIM = 31
HISTORY_STEPS = 5


class HistoryActor(MLPModel):
    """The actor reads live observations plus velocity inferred from five frames."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.obs_dim != OBS_DIM:
            raise ValueError(f"Expected {OBS_DIM} current inputs, got {self.obs_dim}")
        self.encoder = nn.Sequential(
            nn.Linear(HISTORY_STEPS * OBS_DIM, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 3),
        )

    def _get_latent_dim(self) -> int:
        return self.obs_dim + 3

    def get_latent(self, obs, masks=None, hidden_state=None):
        live = super().get_latent(obs, masks, hidden_state)
        velocity = self.encoder(obs["history"]).detach()
        return torch.cat((live, velocity), dim=-1)


class HistoryPPO(PPO):
    """PPO updates the actor and critic. A separate loss supervises the encoder."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoder_optimizer = torch.optim.Adam(self.actor.encoder.parameters(), lr=1e-3)

    def update(self):
        count = self.storage.step
        samples = self.storage.observations[:count].reshape(-1)
        history, velocity = samples["history"], samples["velocity_target"]
        metrics = super().update()
        loss_total = torch.zeros((), device=history.device)
        batches = 0
        for _ in range(self.num_learning_epochs):
            ids = torch.randperm(len(history), device=history.device)
            for part in ids.tensor_split(self.num_mini_batches):
                loss = nn.functional.mse_loss(self.actor.encoder(history[part]), velocity[part])
                self.encoder_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.encoder.parameters(), .1)
                self.encoder_optimizer.step()
                loss_total.add_(loss.detach())
                batches += 1
        metrics["velocity_encoder_mse"] = (loss_total / batches).item()
        return metrics

    def save(self):
        state = super().save()
        state["encoder_optimizer_state_dict"] = self.encoder_optimizer.state_dict()
        return state

    def load(self, loaded_dict, load_cfg, strict):
        iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            self.encoder_optimizer.load_state_dict(loaded_dict["encoder_optimizer_state_dict"])
        return iteration


def training_config(sequence, seed):
    """Keep PPO and sample budgets matched between the history and one-frame groups."""
    actor = "fudan_policy:HistoryActor" if sequence else "rsl_rl.models:MLPModel"
    algorithm = "fudan_policy:HistoryPPO" if sequence else "rsl_rl.algorithms:PPO"
    return {
        "seed": seed, "num_steps_per_env": 48, "save_interval": 10, "logger": "tensorboard",
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {"class_name": actor, "hidden_dims": [128, 64, 32], "activation": "elu",
                  "distribution_cfg": {"class_name": "rsl_rl.modules.distribution:GaussianDistribution",
                                       "init_std": .5}},
        "critic": {"class_name": "rsl_rl.models:MLPModel", "hidden_dims": [256, 128, 64], "activation": "elu"},
        "algorithm": {"class_name": algorithm, "value_loss_coef": 1., "use_clipped_value_loss": True,
                      "clip_param": .2, "entropy_coef": .01, "num_learning_epochs": 5,
                      "num_mini_batches": 4, "learning_rate": 1e-3, "schedule": "adaptive",
                      "gamma": .99, "lam": .95, "desired_kl": .005, "max_grad_norm": 1.},
    }

