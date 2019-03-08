import math
import numpy as np
import torch
from torch.nn.parameter import Parameter

"""
Second attempt at writing my own sparseLineat class for pytorch since it is missing as of writing.
This ones tries to make a sparse layer simply by connecting direct operations.
"""

def to_1D(indices, m, n):
    all_indices = torch.arange(end=m*n)
    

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
        
        # we store values sparesly in COO format.
        # we have indices that is a list of x coords and a list of y coords.
        # then we have the values stored at these positions and we have a width and height of the matrix.
        i, j = np.nonzero(mask)
        self.i = Parameter(torch.LongTensor(i.tolist()))
        self.j = Parameter(torch.LongTensor(j.tolist()))
        self.v = Parameter(torch.FloatTensor(self.i.size()))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.v.size(0))
        self.v.data.uniform_(-stdv, stdv)

    def forward(self, input):
        input = input.t()
        # the output has shape m x n
        m = self.size[0]
        n = input.shape[1]
        # for COO we find output values using out[i,] += v * in[j,]
        output = torch.zeros((m, n))
        # indices has to be 1D so [i,] -> i*n:(i+1)*n
        indices = self.i
        print("indices:", indices)
        values = self.v.mul(input.index_select(0, self.j))
        print("values:", values)
        output = output.put(indices, values, accumulate=True)
        return output
        # if output is COO then that will mean 
        # out_i.append( [i]*n )
        # out_j.append( 0:n )
        # out_v.append( v*in[j,] )
        # or
        # print("i:", self.i)
        # out_i = self.i.repeat([n, 1]).t().reshape(-1)
        # print("out i:", out_i)
        # out_j = torch.arange(end=n).repeat([1, self.i.size(0)])
        # print("out j:", out_j)
        # print("in[j,]:", X.index_select(0, self.j))
        # out_v = self.v.mul(X.index_select(0, self.j))
        # print("out_v:", out_v)
        # output = torch.sparse.FloatTensor(torch.cat([out_i, out_j]), out_v, (m, n))
        # print(output.to_dense().t())
        # return output.to_dense().t()
        

    def __repr__(self):
        return self.__class__.__name__ + '(' \
            + 'in_features=' + str(self.in_features) \
            + ', out_features=' + str(self.out_features) + ')'


torch.nn.Embedding
