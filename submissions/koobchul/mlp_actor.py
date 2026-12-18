from flax import linen as nn


class MLPActorBackbone(nn.Module):
    """
    Shared MLP backbone for the actor.

    Input
    -----
    obs:
        [batch_size, input_dim]

    For 5v5:
        [10, 414]

    Output
    ------
    latent:
        [batch_size, second_hidden_dim or hidden_dim]

    Default architecture:
        input -> 256 -> 256
    """

    hidden_dim: int = 256
    second_hidden_dim: int | None = None

    @nn.compact
    def __call__(self, obs):
        x = nn.Dense(self.hidden_dim)(obs)
        x = nn.tanh(x)

        width = self.hidden_dim if self.second_hidden_dim is None else self.second_hidden_dim
        x = nn.Dense(width)(x)
        x = nn.tanh(x)

        return x
