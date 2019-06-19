#!/usr/bin/env python3
import numpy as np
import argparse
from degnlib.degnutil import argument_parsing as argue, read_write as rw, string_util as st


def get_parser():
    parser = argparse.ArgumentParser(description="Get a mask of the nodes that are possible to observe.")
    argue.infile(parser, help="Input matrix file with TF and PK edges, "
                              "from source indicated by column index and target node indicated by row index.")
    argue.outfile(parser)
    parser.add_argument("-pk", "--n-pk", required=True, type=int,
                        help="Number of protein kinases, "
                             "where it is assumed that the nodes are sorted "
                             "so the last entries along axis 1 is the PK nodes.")
    return parser


def get_args():
    args = get_parser().parse_args()
    assert args.n_pk >= 0
    return args


def main(args):
    backward_edges = np.asarray(rw.read_array(args.infile)).T
    backward_edges = (backward_edges != 0).astype(int)
    
    n_prot = backward_edges.shape[0]
    n_pk = args.n_pk
    n_tf = n_prot - n_pk
    observed = np.asarray([1 for _ in range(n_tf)] + [0 for _ in range(n_pk)])
    last_observed = np.zeros(n_prot)
    
    while np.any((last_observed == 0) != (observed == 0)):
        last_observed = observed
        # go back through each edge from the observed ones, adding more nodes to the list of what is observed
        # not inplace
        observed = observed + backward_edges @ observed

    # convert to boolean of dtype int
    observed = (observed != 0).astype(int)
    # write
    args.outfile.write(st.join(observed, '\n') + '\n')


if __name__ == '__main__':
    main(get_args())
