#!/usr/bin/env python3
import numpy as np
import pandas as pd
from pathlib import Path
import configurations as config

"""
This script is for reading and writing to files. 
It is not meant to be run on its own, but rather support other scripts.
"""

def read_array(path):
    """
    General function that reads arrays whether or not they have a certain delimiter, an index and header.
    :param path: string or Path
    :return: pandas array if there are named columns/rows or numpy array otherwise
    """
    # simple int matrix with whitespace delimiter
    try: return np.loadtxt(path, dtype=int)
    except ValueError:
        # simple int matrix with detected delimiter
        sep = detect_delimiter(path)
        try: return np.loadtxt(path, dtype=int, delimiter=sep)
        except ValueError:
            # simple float matrix with detected delimiter
            try: return np.loadtxt(path, delimiter=sep)
            except ValueError:
                has_index = table_has_index(path, sep)
                if has_index: return pd.read_csv(path, index_col=0, sep=sep)
                return pd.read_csv(path, sep=sep)


def write_array(path, array, sep=config.delimiter):
    """
    Write array to path.
    :param path: 
    :param array: 
    :param sep: delimiter character
    :return: None
    """
    # pandas write function
    
    try:
        # if index is not named and is the Int64Index type it should not be written to file by default
        index = array.index.name or not isinstance(array.index, pd.Int64Index)
        array.to_csv(path, sep=sep, index=index)
    except AttributeError:
        # convert to use pandas write function since it formats better than numpy's
        pd.DataFrame(array).to_csv(path, sep=sep, header=False, index=False)


def detect_delimiter(path):
    """
    Detect the delimiter in a file. 
    :param path: string or Path
    :return: string delimiter
    """
    seps = ['\t', ',', ' ', ':', ';']
    counts = []
    
    for line in Path(path).open():
        counts.append([line.count(sep) for sep in seps])
    
    # now we have a table of counts of each possible separator
    counts = np.asarray(counts)
    means = counts.mean(axis=0)
    stds = counts.std(axis=0)
    
    # order from most to least likely.
    # most important is whether there is on average more than one of sep at any line
    # then it is important whether it varies more than 1
    # then sorted by having least deviation
    # and finally by having the largest frequency 
    order = np.lexsort((-means, stds, stds >= 1, means <= 1))
    # the highest sorted sep character is chosen
    return np.asarray(seps)[order[0]].item()


def table_has_index(path, sep):
    """
    Detect whether a file has an index column as the first column of the file.
    :param path: string or Path
    :param sep: value separator
    :return: bool
    """
    handle = Path(path).open()
    # check if first cell is empty
    line = next(handle).split(sep)
    if line[0]: return False
    for line in handle:
        # check if first cell of other lines are empty
        if not line[0]: return False
        # check if first cell of other lines are strings
        try: int(line[0])
        except ValueError: pass
        else: return False
    return True
    

