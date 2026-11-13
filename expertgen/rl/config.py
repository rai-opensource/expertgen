from dataclasses import asdict, dataclass, field


@dataclass
class TD3Cfgs:
    agent: str = "fasttd3"
    """the agent to use: fasttd3"""

    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""

    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    device_rank: int = 0
    """the rank of the device"""

    critic_learning_rate: float = 0.0003
    """the learning rate of the critic"""

    actor_learning_rate: float = 0.0003
    """the learning rate for the actor"""

    critic_learning_rate_end: float = 0.0003
    """the learning rate of the critic at the end of training"""

    actor_learning_rate_end: float = 0.0003
    """the learning rate for the actor at the end of training"""

    weight_decay: float = 0.1
    """the weight decay of the optimizer"""

    buffer_size: int = 16384
    """the replay memory buffer size"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.99
    """the discount factor gamma"""

    tau: float = 0.1
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 16384
    """the batch size of sample from the replay memory"""

    policy_noise: float = 0.001
    """the scale of policy noise"""

    std_min: float = 0.005
    """the minimum scale of noise"""

    std_max: float = 0.4
    """the maximum scale of noise"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_learning_starts: int = 10
    """timestep to start policy learning"""

    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""

    noise_clip: float = 0.5
    """noise clip parameter of the Target Policy Smoothing Regularization"""

    num_updates: int = 2
    """the number of updates to perform per step"""

    init_scale: float = 0.01
    """the scale of the initial parameters"""

    num_atoms: int = 101
    """the number of atoms"""

    v_min: float = -1000.0
    """the minimum value of the support"""

    v_max: float = 1000.0
    """the maximum value of the support"""

    critic_hidden_dim: int = 1024
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_sem: bool = False
    """whether to use SEM in the networks"""

    use_cdq: bool = True
    """whether to use Clipped Double Q-learning"""

    measure_burnin: int = 3
    """Number of burn-in iterations for speed measure."""

    compile: bool = True
    """whether to use torch.compile."""

    compile_mode: str = "reduce-overhead"
    """the mode of torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    reward_normalization: bool = True
    """whether to enable reward normalization"""

    use_grad_norm_clipping: bool = False
    """whether to use gradient norm clipping."""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    disable_bootstrap: bool = False
    """Whether to disable bootstrap in the critic learning"""

    zero_init: bool = False
    """Whether to use zero initialization"""

    action_bounds: float = 1.0
    """the bounds of the action space (-action_bounds, action_bounds)"""

    save_interval: int = 5000
    """the interval to save the model"""

@dataclass
class TrainConfig:
    seed: int = 42
    checkpoint: str = ""
    num_envs: int = 1024
    max_iterations: int = 100000
    init_at_random_ep_length: bool = False
    rl_device: str = "cuda:0"
    wandb: bool = False
    wandb_project: str = "expertgen"
    wandb_runname: str = ""
    save_dir: str = "logs"
    alg_cfgs: TD3Cfgs = field(default_factory=TD3Cfgs)

    def to_dict(self):
        return asdict(self)
