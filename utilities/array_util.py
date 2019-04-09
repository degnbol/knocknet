#!/usr/bin/env python3
import builtins as bi
import math
import numpy as np
import pandas as pd
import theano as th
from theano.tensor.nlinalg import matrix_inverse as tensor_inv
from theano.tensor.extra_ops import fill_diagonal as tensor_fill_diagonal
from theano import sparse as sp, tensor as T
import scipy.sparse as spsp

"""
This script is for utilities related to arrays, 
e.g. numpy, scipy arrays as well as arrays from different neural net libraries.
"""


def sum(array):
    """
    Sum over all values in either a numpy or pandas array
    :param array: numpy or pandas array
    :return: numpy number sum
    """
    try: return array.sum(skipna=True).sum()
    except TypeError: return array.sum()


def min(array):
    try: return array.values.min()
    except AttributeError: return array.min()

    
def max(array):
    try: return array.values.max()
    except AttributeError: return array.max()


def mean(array):
    try: return array.values.mean()
    except AttributeError: return array.mean()


def median(array):
    try: return np.median(array.values)
    except AttributeError: return np.median(array)


def std(array):
    try: return array.values.std()
    except AttributeError: return array.std()


def index(array, idx):
    """
    Returns what you would like array[index] to return, but it doesn't when mixing pandas and numpy arrays.
    :param array: numpy or pandas array
    :param idx: numpy or pandas array
    :return: array with same format as input array
    """
    if is_pandas(array) and not is_pandas(idx):
        return array[pd.DataFrame(idx, columns=array.columns, index=array.index)]
    if not is_pandas(array) and is_pandas(idx):
        return array[idx.values]
    return array[idx]


def std_across(arrays):
    """
    Get the mean standard deviation across arrays, 
    only getting standard deviations between arrays and not within arrays.
    :param arrays: list of theano arrays
    :return: float std
    """
    return stack(arrays).std(axis=0).mean().eval().item()


def stack(tensors):
    """
    Stack tensors, e.g. 2D tensors of same shape to make a 3D tensor.
    :param tensors: theano tensors or theano sparse tensors
    :return: theano tensor.
    """
    try: return T.stack(tensors)
    except TypeError: pass
    for i in range(len(tensors)):
        try: tensors[i] = tensors[i].toarray()
        except AttributeError: pass
    return T.stack(tensors)


def concat(arrays):
    """
    Concat arrays assumed to be 2D along axis 0.
    :param arrays: collection of pandas DataFrames or numpy arrays
    :return: pandas DataFrame or numpy array
    """
    try: return pd.concat(arrays)
    except TypeError: return np.concatenate([np.atleast_2d(a) for a in arrays])


def concat_pandas(arrays, group=""):
    """
    Concat pandas tables by adding extra rows.
    Optionally a new column is added differentiating between each table.
    :param arrays: collection of pandas arrays, if dict, the keys can be used to differentiate them as new column.
    :param group: string name of the new column that groups tables. Ignore to not add.
    :return: 
    """
    if not group: return pd.concat(arrays)
    return pd.concat(arrays, names=[group]).reset_index(level=0)


def get_columns(array):
    """
    Get column names from an array assumed to be a 2D table
    :param array: pandas or numpy
    :return: Index or list
    """
    try: return array.columns
    except AttributeError:
        return list(range(np.atleast_2d(array).shape[1]))


def where(logical):
    return np.nonzero(logical)[0][0]


def normal_matrix(matrix):
    """Create a matrix with normal random values using param matrix as mask."""
    matrix = np.asarray(matrix, dtype=bool)
    std = 1. / math.sqrt(matrix.shape[0] * matrix.shape[1])
    out = np.random.normal(scale=std, size=matrix.shape)
    out[~matrix] = 0
    return np.asarray(out, dtype='float32')


def shared(matrix, name):
    """Convert an array to a shared sparse or dense theano matrix depending on all values being allowed.
    """
    assert matrix is not None and name
    matrix = np.asarray(matrix, dtype='float32')
    if np.sum(matrix == 0) == 0: return th.shared(matrix, name)
    # if there are values set to zero, it is assumed they should NOT be changed.
    # this is accomplished by using a sparse matrix, and structure_dot.
    # VERY IMPORTANT!! has to be csc, csr diverges the cost and is just very weird
    matrix = spsp.csc_matrix(matrix, dtype='float32')
    return sp.shared(matrix, name)
    


def variable_to_array(variable):
    """
    Convert a theano variable to a numpy array
    :param variable: theano variable
    :return: dense numpy array
    """
    array = variable.eval()
    if not is_sparse(array): return array
    return array.toarray()  # don't use todense


def col(vec):
    """
    Force a theano vector to be column vector
    :param vec: 1d vector
    :return: 2d column vector
    """
    return vec.dimshuffle(0, 'x')


def super_dot(As, B):
    """
    Theano helper function
    Do matrix multiplication (dot) as A . B but for each column in B a different A is used. 
    :param As: list of As, assumed to have length of B shape 1 (width)
    :param B: 
    :return:
    """
    tensors = [col(As[i].dot(B[:, i])) for i in range(len(As))]
    return T.concatenate(tensors, axis=1)


def is_sparse(array):
    return hasattr(array, "toarray")


def dot(a, b):
    """
    Theano dot that allows both sparse and dense for a but not flexible for b.
    :param a: 
    :param b: 
    :return: 
    """
    return sp.structured_dot(a, b) if is_sparse(a) else T.dot(a, b)


def inv(a):
    if is_tensor(a): return tensor_inv(a)
    return np.linalg.inv(a)


def eye(n, m=None, k=0, dtype=None):
    if is_tensor(n): return T.eye(n, m, k, dtype)
    return np.eye(n, m, k, dtype)


def fill_diagonal(a, val):
    if is_tensor(a): return tensor_fill_diagonal(a, val)
    return np.fill_diagonal(a, val)


def dotT(weight, matrix):
    """Transpose matrix multiplication. 
    Transpose matrix and result as well. Purpose is to allow for vectors within each row that are weighed by the weight matrix.
    :param weight: sparse or dense weight m x n matrix, where m is number of features of output and n is number of 
    features for input.
    :param matrix: input n x p matrix, where n is number of features for input and p is number of input vectors.
    """
    assert weight is not None and matrix is not None
    return T.transpose(dot(weight, T.transpose(matrix)))


def zeros_like(sparse_matrix, name=None):
    """Create a sparse matrix with indices like another with values that are zero."""
    # get scipy sparse csc matrix
    try: sparse_matrix = sparse_matrix.get_value()
    except AttributeError: pass
    matrix = sparse_matrix.copy()
    matrix.data[:] = 0
    return th.shared(matrix) if name is None else th.shared(matrix, name)


def MSE(y, target):
    """
    Mean squared error used typically as cost function for theano network.
    :param y: prediction_function matrix
    :param target: target matrix
    :return: a symbolic theano scalar variable that is the MSE cost
    """
    return T.mean((y - target) ** 2) / 2


def set_indices(tensor, indices, value):
    """
    This is supposedly still differentiable using magic.
    Set fields in tensor at given indices to the given value
    :param tensor: a theano tensor to change.
    :param indices: boolean indexing tensor (mask) to choose the positions to change.
    :param value: the value to insert.
    :return: the changed tensor, where the positions are set to the given value.
    """
    return T.set_subtensor(tensor[indices], value)


def lasso_cost(weights, lasso):
    """
    Lasso cost for sparse or dense weight matrices
    :param weights: sparse or dense matrix shared variable or list of them
    :param lasso: lasso coefficient weighing the cost
    :return: the cost, theano scalar variable
    """
    if not isinstance(weights, list): weights = [weights]
    sums = []
    for weight in weights:
        if is_sparse(weight): weight = sp.csm_data(weight)
        sums.append(T.mean(T.abs_(weight)))
    return bi.sum(sums) * lasso


def is_tensor(a):
    return hasattr(a, "eval")


def is_fully_named_pandas(array):
    """
    Return whether array is a pandas DataFrame with both index and column names 
    which are not the default RangeIndex.
    :param array: 
    :return: bool
    """
    try:
        return not isinstance(array.index, pd.RangeIndex) and \
               not isinstance(array.columns, pd.RangeIndex)
    except AttributeError: return False


def to_pandas(array, index=None, columns=None, digits=3):
    """
    Create a pandas array optionally using incrementing index and column names
    :param array: numpy array or pandas array
    :param index: string index identifier or list of index names
    :param columns: string column identifier or list of column names
    :param digits: int number of digits to use for incremented naming
    :return: pandas DataFrame
    """
    l_index, l_columns = array.shape
    if index is not None:
        try: index = pd.Index(index)
        except TypeError:
            index = [index + "{:0{digits}d}".format(i, digits=digits) for i in range(l_index)]
    if columns is not None:
        try: columns = pd.Index(columns)
        except TypeError:
            columns = [columns + "{:0{digits}d}".format(i, digits=digits) for i in range(l_columns)]
    
    try:  # make sure to handle the case of array being pandas
        array.index = index
        array.columns = columns
    except AttributeError:
        array = pd.DataFrame(array, index=index, columns=columns)
    finally: return array
    

def to_edges(array, threshold=0.):
    """
    Convert an array to DataFrame of edges, using a cutoff to remove weak connections. 
    The values in the array are put in a column named "weight"
    :param array: pandas array, column names are from nodes, index names are target nodes
    :param threshold: float threshold. keep edge with weight x if abs(x) > threshold
    :return: pandas DataFrame
    """
    return pd.DataFrame(list(yield_edges(array, threshold=threshold)), columns=["source", "target", "weight"])


def yield_edges(array, threshold=0.):
    """
    Yield edges from array. Optional threshold can be used to ignore weak connections.
    :param array: pandas array, column names are from nodes, index names are target nodes
    :param threshold: float threshold. yield edge with weight x if abs(x) > threshold
    :return: generator [source, target, weight]
    """
    for source in array:
        for target in array.index:
            weight = array[source][target]
            if abs(weight) > threshold:
                yield [source, target, weight]


def arrays_to_edges(arrays, threshold=0., group=""):
    """
    Use multiple arrays where edges are taken from all if they are stronger than a threshold.
    Optionally values from each group get a descriptor added to a new grouping column to tell them apart.
    :param arrays: collection of arrays, use dict so dict keys can be used as the descriptor of the array.
    :param threshold: float threshold to filter edge strength.
    :param group: string name to use for a new column to tell original arrays apart.
    :return: pandas DataFrame
    """
    try: arrays = {k:to_edges(a, threshold=threshold) for k,a in arrays.items()}
    except AttributeError: arrays = [to_edges(a, threshold=threshold) for a in arrays]
    return concat_pandas(arrays, group)


def to_nodes(names, **properties):
    """
    Convert a collection of names to pandas DataFrame with columns "name", and keys from properties argument.
    :param names: list or other collection
    :param properties: keyword properties, e.g. type="pk"
    :return: pandas DataFrame
    """
    nodes = pd.DataFrame(names, columns=["name"])
    for k, v in properties.items(): nodes[k] = v
    return nodes
    

def names_to_nodes(names):
    """
    Use multiple name lists.
    Optionally values from each group get a descriptor added to a new grouping column to tell them apart.
    :param names: collection of name collections, e.g. dict of strings.
    use dict so dict keys can be used as the descriptor of the list elements.
    :return: pandas DataFrame
    """
    return concat_pandas({k: to_nodes(n) for k,n in names.items()}, group="type")


def is_pandas(array):
    return hasattr(array, "columns")


def remove_column_index(array, index):
    """
    Drop a range of columns from a pandas dataframe
    :param array: pandas dataframe
    :param index: iterable e.g. range or list or 1D array
    :return: array with the columns determined by index removed
    """
    columns = np.asarray(array.columns)[index]
    return array.drop(columns, axis=1)


def remove_row_index(array, index):
    """
    Drop a range of rows from a pandas dataframe
    :param array: pandas dataframe
    :param index: iterable e.g. range or list or 1D array
    :return: array with the rows determined by index removed
    """
    rows = np.asarray(array.index)[index]
    return array.drop(rows, axis=0)


def insert_column(array, index, column, value):
    """
    Insert a column in a pandas dataframe
    :param array: pandas dataframe
    :param index: position to insert the column in
    :param column: string name of column to insert
    :param value: value to insert in the row
    :return: pandas dataframe
    """
    # we want to not do inline to be consistent with the insert_row function
    array = array.copy()
    array.insert(index, column, value)
    return array


def insert_row(array, index, row, value):
    """
    Insert a row in a pandas dataframe
    :param array: pandas dataframe
    :param index: position to insert the row in
    :param row: string name of row to insert
    :param value: value to insert in the row
    :return: pandas dataframe
    """
    # there's something weird happening if you use "..." as pandas index
    if row == "...": row = ".."
    insert = pd.DataFrame(value, columns=array.columns, index=[row])
    return pd.concat((array.iloc[:index,], insert, array.iloc[index:,]))


def covariance(arr):
    """
    Fix the small difference from symmetry that can occur in the covariance estimate.
    :param arr: 
    :return: 
    """
    return symmetric(np.cov(arr))


def precision(arr):
    """
    Get the estimated precision matrix given observations.
    Fix the small difference from symmetry that can occur in the inverse estimate.
    :param arr: observations of variables. 
    Each row is a variable, each column is observations across variables.
    :return: estimated precision matrix. 
    """
    return symmetric(np.linalg.inv(covariance(arr)))


def partial_correlation(arr):
    """
    Get the estimated partial correlation matrix given observations.
    :param arr: observations of variables. 
    Each row is a variable, each column is observations across variables.
    :return: estimated partial correlation matrix. 
    """
    r_ij = precision(arr)
    r_ii = r_jj = np.diag(r_ij)
    pcor = -r_ij / np.sqrt(np.outer(r_ii, r_jj))
    np.fill_diagonal(pcor, 1)
    return pcor


def symmetric(arr):
    """
    Force an array to be symmetrical by averaging.
    :param arr: array that ideally is close to symmetric.
    :return: symmetric array
    """
    return (arr + arr.T) / 2




    