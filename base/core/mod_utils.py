""" Utils for the learning module. """
import random
import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Collection of Non-linear Activations
# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


activations = {
    'tanh': nn.Tanh(),
    'elu': nn.ELU(),
    'relu': nn.LeakyReLU(),
}


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# Update Functions
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

def soft_update(target, source, tau):
    """Blend parameters from a source network into a target using Polyak averaging.

    Args:
        target (nn.Module): Model receiving the smoothed parameters.
        source (nn.Module): Model providing the current parameters.
        tau (float): Interpolation factor controlling the update rate.
    """
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            target_param.data * (1.0 - tau) + param.data * tau)


def hard_update(target, source):
    """Copy parameters from source to target without smoothing.

    Args:
        target (nn.Module): Destination network receiving parameters.
        source (nn.Module): Source network providing parameters.
    """
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(param.data)


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # Noise
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class LayerNorm(nn.Module):
    """Custom layer normalisation with explicit documentation of intermediate computations.

    The implementation mirrors PyTorch's LayerNorm but keeps parameters accessible for genetic operations.
    """

    def __init__(self, features, eps=1e-6):
        """Initialise learnable scaling and bias parameters.

        Args:
            features (int): Feature dimension per sample.
            eps (float): Numerical stability constant added to the variance.
        """
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        """Normalise each sample and apply learnable affine transformation.

        Args:
            x (torch.Tensor): Input tensor where normalisation is applied across the last dimension.
        Returns:
            torch.Tensor: Normalised tensor with learned scaling and bias.
        """
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class GaussianNoise:
    """Stateless Gaussian noise process with documentation for every step.
    """

    def __init__(self, action_dimension, sd=0.1, mu=0):
        """Configure the Gaussian noise parameters and reset the internal state.

        Args:
            action_dimension (int): Number of action components to sample noise for.
            sd (float): Standard deviation of the Gaussian distribution.
            mu (float): Mean of the Gaussian distribution.
        """
        self.action_dimension = action_dimension
        self.sd = sd
        self.mu = mu

        self.reset()

    def reset(self):
        """Reset the internal noise state to the mean value.
        """
        self.state = np.ones(self.action_dimension) * self.mu

    def noise(self):
        """Sample Gaussian noise using the configured statistics.

        Returns:
            np.ndarray: Random vector with independent Gaussian components.
        """
        return np.random.normal(self.mu, self.sd, self.action_dimension)


class OUNoise:
    """Ornstein-Uhlenbeck process used for temporally correlated exploration noise.
    """

    def __init__(self, action_dimension, scale=0.3, mu=0, theta=0.15, sigma=0.2):
        """Initialise process parameters and reset state.

        Args:
            action_dimension (int): Dimensionality of the action space.
            scale (float): Multiplicative factor applied to the generated noise.
            mu (float): Mean reversion point.
            theta (float): Speed of mean reversion.
            sigma (float): Volatility parameter.
        """
        self.action_dimension = action_dimension
        self.scale = scale
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dimension) * self.mu
        self.reset()

    def reset(self):
        """Reset the internal noise state to the mean value.
        """
        self.state = np.ones(self.action_dimension) * self.mu

    def noise(self):
        """Generate temporally correlated noise and update the internal state.
        """
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state * self.scale


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # Convertors
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


def to_numpy(var):
    """Detach a tensor and convert it to a NumPy array.

    Args:
        var (torch.Tensor): Tensor to convert.
    Returns:
        np.ndarray: Copy of the tensor data on CPU.
    """
    return var.data.numpy()


def to_tensor(ndarray, volatile=False, requires_grad=False):
    """Convert a NumPy array into a float tensor with optional autograd flags.

    Args:
        ndarray (np.ndarray): Array to wrap as a tensor.
        volatile (bool): Legacy flag for inference-only tensors.
        requires_grad (bool): Whether autograd should track operations on the tensor.
    Returns:
        torch.autograd.Variable: Tensor variable ready for network consumption.
    """
    return Variable(torch.from_numpy(ndarray).float(), volatile=volatile, requires_grad=requires_grad)


def pickle_obj(filename, object):
    """Serialise a Python object to disk using pickle.

    Args:
        filename (str): Destination path.
        object (Any): Python object to serialise.
    """
    handle = open(filename, "wb")
    pickle.dump(object, handle)


def unpickle_obj(filename):
    """Load a Python object from a pickle file.

    Args:
        filename (str): Path to the pickle file.
    Returns:
        Any: Deserialised Python object.
    """
    with open(filename, 'rb') as f:
        return pickle.load(f)


def odict_to_numpy(odict):
    """Flatten an ordered dictionary of numpy arrays/floats into a single array.

    Args:
        odict (OrderedDict): Container with array-like values.
    Returns:
        np.ndarray: Concatenated vector of all entries.
    """
    l = list(odict.values())
    state = l[0]
    for i in range(1, len(l)):
        if isinstance(l[i], np.ndarray):
            state = np.concatenate((state, l[i]))
        else:  # Floats
            state = np.concatenate((state, np.array([l[i]])))
    return state


def min_max_normalize(x):
    """Rescale data to the [0, 1] range using min-max normalisation.

    Args:
        x (np.ndarray): Input values.
    Returns:
        np.ndarray: Normalised array.
    """
    min_x = np.min(x)
    max_x = np.max(x)
    return (x - min_x) / (max_x - min_x)


def is_lnorm_key(key):
    """Check if a parameter name corresponds to a layer-normalisation tensor.

    Args:
        key (str): Parameter name.
    Returns:
        bool: True when the parameter belongs to a layer-norm module.
    """
    return key.startswith('lnorm')


def fanin_init(size, fanin=None):
    """Initialise weights with a uniform distribution controlled by fan-in.

    Args:
        size (tuple): Desired tensor shape.
        fanin (int, optional): Override for the input dimensionality. Defaults to size[0].
    Returns:
        torch.Tensor: Tensor initialised uniformly in [-v, v].
    """
    fanin = fanin or size[0]
    #v = 1. / np.sqrt(fanin)
    v = 0.008
    return torch.Tensor(size).uniform_(-v, v)

