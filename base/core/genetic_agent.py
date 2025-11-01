"""Genetic agent definitions enriched with detailed procedural explanations."""
import torch
import torch.nn as nn
from torch.optim import Adam
from parameters import Parameters
from core import replay_memory
from core.mod_utils import is_lnorm_key, LayerNorm, activations



class GeneticAgent:
    """Evolutionary individual wrapper with exhaustive documentation of each step.

    Responsibilities:
        * Hold policy parameters and optimisation utilities.
        * Maintain individual replay buffers for mutation and crossover operations.
        * Provide cloning utilities for combining parental behaviour under critic guidance.
    """
    def __init__(self, args: Parameters):
        """Prepare actor network, optimisers, and individual replay buffers.

        Steps:
            1. Store the configuration parameters for later reference.
            2. Instantiate the actor network and its optimiser.
            3. Create standard and critical replay buffers dedicated to the individual.
            4. Configure the mean squared error loss used during cloning.
        """

        self.args = args

        self.actor = Actor(args)
        self.actor_optim = Adam(self.actor.parameters(), lr=1e-3)

        self.buffer = replay_memory.ReplayMemory(self.args.individual_bs, args.device)
        self.critical_buffer = replay_memory.ReplayMemory(self.args.individual_bs, args.device)
        self.loss = nn.MSELoss()

    def update_parameters(self, batch, p1, p2, critic) -> float:
        """Blend parental behaviours using critic-guided crossover with full narration.

        Workflow:
            1. Extract state tensors from the supplied batch for action evaluation.
            2. Query both parent actors to obtain their respective actions.
            3. Use the critic to compute Q-values for each action and filter superior samples.
            4. Concatenate state-action pairs from the better-performing parent at each timestep.
            5. Compute a cloning loss encouraging the current actor to imitate the selected actions.
            6. Backpropagate the loss and return the mean squared error component for logging.
        """
        state_batch, _, _, _, _ = batch

        #  Redeem parents' actions
        p1_action = p1(state_batch)
        p2_action = p2(state_batch)

        #  Redeem parents' Qs
        p1_q1,p1_q2 = critic(state_batch, p1_action)
        p1_q = torch.min(p1_q1,p1_q2).flatten()
        p2_q1,p2_q2 = critic(state_batch, p2_action)
        p2_q = torch.min(p2_q1,p2_q2).flatten()

        #  Select best behaving pparent based on Q-filtering:
        eps = 10**-5  # selection threshold -- how much better one action is wrt the other
        action_batch = torch.cat((p1_action[p1_q - p2_q > eps], p2_action[p2_q - p1_q >= eps])).detach()
        state_batch  = torch.cat((state_batch[p1_q - p2_q > eps], state_batch[p2_q - p1_q >= eps]))
        actor_action = self.actor(state_batch)

        #  Actor update
        self.actor_optim.zero_grad()
        sq = (actor_action - action_batch)**2  
        policy_loss = torch.sum(sq) + torch.mean(actor_action**2)   # clonning loss
        policy_mse = torch.mean(sq)
        policy_loss.backward()
        self.actor_optim.step()

        return policy_mse.item()

    def load_from_dict(self,actor_dict : dict):
        """Replace the actor instance with one loaded from a serialized dictionary.

        Args:
            actor_dict (dict): State dictionary describing a pre-trained actor network.
        """
        self.actor = actor_dict





class Actor(nn.Module):
    """Policy network used by both genetic and gradient-based learners with detailed commentary.

    The actor provides utilities for action selection, novelty computation, and parameter introspection.
    """

    def __init__(self, args, init=False):
        """Construct the multilayer actor network according to configuration settings.

        Steps:
            1. Record arguments for later device placement and helper operations.
            2. Build sequential layers including normalisation and activation modules.
            3. Finalise the network structure and move it to the requested device.
        """
        super(Actor, self).__init__()
        self.args = args
        h = args.hidden_size
        L = args.num_layers
        activation = activations[args.activation_actor.lower()]

        layers = []

        # Input Layer 
        layers.extend([
            # nn.BatchNorm1d(args.state_dim, affine=True, track_running_stats=True),
            nn.Linear(args.state_dim, h),
            activation,
        ])
        
        # Hidden Layers
        for _ in range(L):
            layers.extend([
                nn.Linear(h, h),
                LayerNorm(h),
                activation
            ])

        # Output Layer 
        layers.extend([
            nn.Linear(h, args.action_dim),
            nn.Tanh(),
        ])
            
        self.net = nn.Sequential(*layers)
        self.to(args.device)

    def forward(self, state : torch.tensor) -> torch.tensor:
        """Pass a batch of states through the actor network.

        Args:
            state (torch.Tensor): Batch of normalised observations.
        Returns:
            torch.Tensor: Corresponding action values within [-1, 1] due to final tanh.
        """
        return self.net(state)

    def select_action(self, state : torch.tensor):
        """Prepare a single observation and return the numpy action.

        Args:
            state (np.ndarray or torch.Tensor): Single observation to evaluate.
        Returns:
            np.ndarray: Flattened action ready for the environment interface.
        """
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.args.device)
        return self.forward(state).cpu().data.numpy().flatten()

    def get_novelty(self, batch):
        """Compute how surprising the actor's behaviour is relative to stored actions.

        Args:
            batch (tuple): Batch containing states and reference actions.
        Returns:
            float: Mean squared error between stored and current actions as a novelty score.
        """
        state_batch, action_batch, _, _, _ = batch
        novelty = torch.mean(torch.sum((action_batch - self.forward(state_batch))**2, dim=-1))
        self.novelty = novelty.item()
        return self.novelty

    # function to return current pytorch gradient in same order as genome's flattened parameter vector
    def extract_grad(self):
        """Flatten all learnable weight gradients except biases and layer norms.

        Returns:
            torch.Tensor: Concatenated gradient vector matching the genome representation.
        """
        tot_size = self.count_parameters()
        pvec = torch.zeros(tot_size, dtype=torch.float32).to(self.args.device)
        count = 0
        for name, param in self.named_parameters():
            if is_lnorm_key(name) or len(param.shape) != 2:
                continue
            sz = param.numel()
            pvec[count:count + sz] = param.grad.view(-1)
            count += sz
        return pvec.detach().clone()

    # function to grab current flattened neural network weights
    def extract_parameters(self):
        """Return a flattened vector containing all eligible network weights.

        Returns:
            torch.Tensor: Concatenated parameter tensor aligned with genetic representation.
        """
        tot_size = self.count_parameters()
        pvec = torch.zeros(tot_size, dtype=torch.float32).to(self.args.device)
        count = 0
        for name, param in self.named_parameters():
            if is_lnorm_key(name) or len(param.shape) != 2:
                continue
            sz = param.numel()
            pvec[count:count + sz] = param.view(-1)
            count += sz
        return pvec.detach().clone()

    # function to inject a flat vector of ANN parameters into the model's current neural network weights
    def inject_parameters(self, pvec):
        """Load a flattened parameter vector into the network weights.

        Args:
            pvec (torch.Tensor): Flattened parameter vector produced by :meth:`extract_parameters`.
        """
        count = 0
        for name, param in self.named_parameters():
            # only alter W -- skip norms and biases
            if is_lnorm_key(name) or len(param.shape) != 2:
                continue
            sz = param.numel()
            raw = pvec[count:count + sz]
            reshaped = raw.view(param.size())
            param.data.copy_(reshaped.data)
            count += sz

    # count how many parameters are in the model
    def count_parameters(self):
        """Count eligible parameters excluding layer-norm statistics and biases.

        Returns:
            int: Number of parameters considered in genetic vectors.
        """
        count = 0
        for name, param in self.named_parameters():
            if is_lnorm_key(name) or len(param.shape) != 2:
                continue
            count += param.numel()
        return count


