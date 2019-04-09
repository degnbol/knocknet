#!/usr/bin/env python3
import numpy as np
import pandas as pd
from scipy import sparse as spsp
import theano as th
from theano import tensor as T
from utilities import array_util as ar

"""
This script is for testing if design functions are working.
"""

array00 = np.asarray([2, 3])
array01 = np.asarray([1, 0])
array02 = np.asarray([[2, -4],
                      [3, 4]])
array03 = np.asarray([[1, 1],
                      [0, 1]])
array00p = pd.DataFrame(array00)
array01p = pd.DataFrame(array01)
array02p = pd.DataFrame(array02)
array03p = pd.DataFrame(array03)
array00s = ar.shared(array00, "array00")
array01sp = ar.shared(array01, "array01")
array02s = ar.shared(array02, "array02")
array03s = th.shared(array03, "array03")
array03sp = ar.shared(array03, "array03")

def test_is_sparse():
    assert not ar.is_sparse(array00)
    assert not ar.is_sparse(array00s)
    assert ar.is_sparse(spsp.csc_matrix(array01))
    assert ar.is_sparse(array01sp)


def test_sum():
    assert ar.sum(array00) == 5
    assert ar.sum(array00p) == 5


def test_std():
    assert ar.std(array00) == 0.5
    assert ar.std(pd.DataFrame(array00)) == 0.5


def test_std_across():
    assert ar.std_across([array00, array01]) == 1
    # doesn't work with 1 dimensional arrays
    # assert ar.std_across([array00s, array01s]) == 1
    assert ar.std_across([array02s, array03sp]) == (.5 + 2.5 + 1.5 + 1.5) / 4


def test_variable_to_array():
    assert 2 in ar.variable_to_array(array00s)
    assert 0 in ar.variable_to_array(array01sp)

def test_index():
    # basic pandas test, this should not fail unless there are installation and package issues
    array00p == 2
    assert ar.sum(ar.index(array02, array03 == 1)) == 2 - 4 + 4
    assert ar.sum(ar.index(array02, array03p == 1)) == 2 - 4 + 4
    assert ar.sum(ar.index(array02p, array03 == 1)) == 2 - 4 + 4
    assert ar.sum(ar.index(array02p, array03p == 1)) == 2 - 4 + 4


def test_mul():
    assert np.all(array02s.dot(array03s).eval() == array02.dot(array03))
    assert np.all(T.dot(array02s, array03s).eval() == array02.dot(array03))
    assert np.all(ar.dot(array02s, array03s).eval() == array02.dot(array03))
    assert np.all(ar.dot(array03sp, array02s).eval() == array03.dot(array02))


def test_partial_correlation():
    # from https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/matrpaco.htm
    m = [[42.2, 11.2, 31.9, 167.1],
         [48.6, 10.6, 13.2, 174.4],
         [42.6, 10.6, 28.7, 160.8],
         [39.0, 10.4, 26.1, 162.0],
         [34.7,  9.3, 30.1, 140.8],
         [44.5, 10.8,  8.5, 174.6],
         [39.1, 10.7, 24.3, 163.7],
         [40.1, 10.0, 18.6, 174.5],
         [45.9, 12.0, 20.4, 185.7]]
    pcor = [[ 1.0000, 0.4317, -0.4566,  0.1054],
            [ 0.4317, 1.0000,  0.6972,  0.7268],
            [-0.4566, 0.6972,  1.0000, -0.6478],
            [ 0.1054, 0.7268, -0.6478,  1.0000]]
    m = np.asarray(m).T
    pcor = np.asarray(pcor)
    
    assert np.all(np.round(ar.partial_correlation(m), 4) == pcor)


