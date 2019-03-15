#!/usr/bin/env python3
import sys
import argparse
import pandas as pd
from degnlib.degnutil import read_write as rw
from utilities import array_util as ar
import matplotlib
if sys.platform == "darwin": matplotlib.use("TkAgg")
from matplotlib import pyplot as plt


def get_parser(add_help=True):
    parser = argparse.ArgumentParser(add_help=add_help,
        description="Plot column(s) from table(s) as line plots with each their own y-axis and a shared x-axis.")
    parser.add_argument("tables", nargs='+', help="Tables with columns to plot.")
    parser.add_argument("-x", "--x", required=True,
                        help="Column name or index of column to plot as x-axis.")
    parser.add_argument("-y", "--y", nargs='*', default=[], 
                        help="Column name(s) or index(es) of column(s) to plot as y-axis.")
    parser.add_argument("-title", "--title", help="Title for the plot.")
    parser.add_argument("-out", "--outfile", help="Path to write plot to.")
    
    return parser


def get_args():
    return get_parser().parse_args()


def main(args):
    # collect to one table
    table = pd.DataFrame(ar.concat(args.tables))
    # handle args based on read table
    if len(args.y) == 0: args.y = [c for c in table.columns if c != args.x]
    
    colors = ['tab:red', 'tab:blue', 'tab:green', 'tab:magenta']
    
    fig, ax1 = plt.subplots()
    if args.title: ax1.set_title(args.title)

    ax1.set_xlabel(args.x)
    ax1.set_ylabel(args.y[0], color=colors[0])
    ax1.plot(table[args.x], table[args.y[0]], color=colors[0])
    ax1.tick_params(axis='y', labelcolor=colors[0])

    for y, col in zip(args.y[1:], colors[1:]):
        # instantiate a second axes that shares the same x-axis
        ax2 = ax1.twinx()
    
        # we already handled the x-label with ax1
        ax2.set_ylabel(y, color=col)
        ax2.plot(table[args.x], table[y], color=col)
        ax2.tick_params(axis='y', labelcolor=col)
    
    fig.tight_layout()
    if args.outfile: plt.savefig(args.outfile)
    else: plt.show()
    plt.clf()


if __name__ == '__main__':
    args = get_args()
    # read before main so other scripts can use main with memory arrays instead of file paths
    args.tables = [rw.read_array(p) for p in args.tables]
    main(args)
