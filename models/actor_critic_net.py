import torch
import torch.nn as nn


class ActorCriticNet(nn.Module):
    """
    Shared CNN actor-critic backbone for PPO/REINFORCE.

    The policy-gradient agents need both a policy and a value estimate from the
    same visual state. This uses a DQN-sized feature extractor so PPO is not
    bottlenecked by a much smaller network than the DQN baseline.
    """

    def __init__(self, input_shape, num_actions):
        super(ActorCriticNet, self).__init__()
        c, h, w = input_shape

        self.actor_conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        self.critic_conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        conv_out_size = 64 * h * w

        self.actor_fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
        )

        self.critic_fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
        )

        self.actor_head = nn.Linear(512, num_actions)
        self.critic_head = nn.Linear(512, 1)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('relu'))
                nn.init.zeros_(module.bias)

        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def forward(self, x):
        actor_x = self.actor_conv(x)
        actor_x = actor_x.view(actor_x.size(0), -1)
        actor_x = self.actor_fc(actor_x)
        logits = self.actor_head(actor_x)

        critic_x = self.critic_conv(x)
        critic_x = critic_x.view(critic_x.size(0), -1)
        critic_x = self.critic_fc(critic_x)
        value = self.critic_head(critic_x)

        return logits, value
