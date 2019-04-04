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



