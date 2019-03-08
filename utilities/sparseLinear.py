import math
import numpy as np
import torch
from torch.nn.parameter import Parameter

"""
Attempt at writing my own sparseLineat class for pytorch since it is missing as of writing.
"""


class SparseMM(torch.autograd.Function):
    def forward(self, sparse, dense):
        self.save_for_backward(sparse, dense)
        return torch.mm(sparse, dense)

    def backward(self, grad_output):
        sparse, dense = self.saved_tensors
        
        if self.needs_input_grad[0]:
            grad_input = torch.mm(sparse.t(), grad_output)
            return grad_input


class SparseLinearFunction(torch.autograd.Function):
    """ Linear function with a sparse tensor as weight"""

    # Note that both forward and backward are @staticmethods
    @staticmethod
    def forward(ctx, input, weight):
        ctx.save_for_backward(input, weight)
        return torch.mm(weight, input.t()).t()

    # This function has only a single output, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        # This is a pattern that is very convenient - at the top of backward
        # unpack saved_tensors and initialize_function all gradients w.r.t. inputs to
        # None. Thanks to the fact that additional trailing Nones are
        # ignored, the return statement is simple even when the function has
        # optional inputs.
        input, weight = ctx.saved_tensors
        grad_input = grad_weight = None

        # These needs_input_grad checks are optional and there only to
        # improve efficiency. If you want to make your code simpler, you can
        # skip them. Returning gradients for inputs that don't require it is
        # not an error.
        if ctx.needs_input_grad[0]:
            grad_input = torch.mm(weight.t(), grad_output.t()).t()
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output.t().mm(input)

        return grad_input, grad_weight



# do exactly as torch.nn.Linear but with sparse matrix instead

class SparseLinear(torch.nn.Module):
    """Sparse version of Linear layer lacking bias.
    :param mask is an array (numpy array) that has ones for the allowed positions and zeros otherwise. 
    If mask is not provided, a mask containing only ones will be used."""
    def __init__(self, in_features, out_features, mask=None):
        super(SparseLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.size = torch.Size([out_features, in_features])
        if mask is None:
            mask = np.ones((out_features, in_features))
        assert mask.shape[0] == out_features
        assert mask.shape[1] == in_features
        
        # we store values sparsely in COO format.
        # we have indices that is a list of x coords and a list of y coords.
        # then we have the values stored at these positions and we have a width and height of the matrix.
        i, j = np.nonzero(mask)
        self.indices = torch.LongTensor([i.tolist(), j.tolist()])
        self.values = torch.FloatTensor(len(i))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.size[0])
        self.values.uniform_(-stdv, stdv)
        self.weight = Parameter(torch.sparse.FloatTensor(self.indices, self.values, self.size))

    def forward(self, input):
        return SparseLinearFunction.apply(input, self.weight)

    def __repr__(self):
        return self.__class__.__name__ + '(' \
            + 'in_features=' + str(self.in_features) \
            + ', out_features=' + str(self.out_features) + ')'

