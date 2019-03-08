#!/usr/bin/env python3
from shlex import split as shell_split
import configurations as config

"""
This script is for functions related to argument parsing, 
e.g. convenience functions for arguments often used.
"""


def verbose(parser):
    """
    Add a verbose setting.
    :param parser: parser to modify
    :return: None
    """
    parser.add_argument("-v", "--verbose", action="store_true", default=config.verbose,
                        help="set flag to print verbosely.")


def silent(parser):
    """
    Add a silent setting.
    :param parser: parser to modify
    :return: None
    """
    parser.add_argument("-s", "--silent", action="store_true", 
                        help="set flag to run silently, i.e. reduce printing.")


def force(parser):
    """
    Add a force setting. 
    Used e.g. to overwrite or delete files.
    :param parser: 
    :return: 
    """
    if not has_argument(parser, "force"):
        parser.add_argument("-f", "--force", action="store_true",
                            help="set flag to force actions.")


def parse_verbose(args):
    """
    Set verbosity setting using verbosity flag choice.
    :param args: parsed args
    :return: None
    """
    config.verbose = args.verbose


def parse_silent(args):
    """
    Set silence setting using silence flag choice.
    :param args: parsed args
    :return: None
    """
    config.silent = args.silent


def parse_args(parser, command):
    """
    Parse arguments given in a string using a given parser 
    where the arguments are split as they would have been in the unix shell.
    :param parser: argparse.ArgumentParser
    :param command: string
    :return: parsed args Namespace
    """
    return parser.parse_args(shell_split(command))


def has_argument(parser, dest):
    """
    Return whether a parser has an optional argument
    :param parser: argparse.ArgumentParser
    :param dest: string dest name of the argument
    :return: bool
    """
    # it seems it works for both _positionals and _optionals
    return dest in [arg.dest for arg in parser._positionals._actions]


# read write arguments


def delimiter(parser):
    parser.add_argument("-sep", "--sep", default=config.delimiter, 
                        help="Delimiter character to separate values in the file.")


# neural net arguments

def epoch(parser):
    parser.add_argument("-ep", "--epochs", type=int, metavar="positive integer", default=config.epochs,
                        help="Number of epochs to train.")


def n_print_training(parser):
    parser.add_argument("-prints", "--prints", dest="n_print_training", type=int, metavar="positive integer",
                        help="The number of times to print train status.", default=config.n_print_training)


def lasso(parser):
    parser.add_argument("-lasso", "--lasso", type=float, default=config.lasso, metavar="positive float",
                        help="Weight of lasso. Default is 0 so turned off due to performance.")


def gradient_descent(parser):
    parser.add_argument("-descent", "--gradient-descent", choices=['sgd', 'adam'], default=config.gradient_descent,
                        help="Gradient descent method to use.")


def batch_size(parser):
    parser.add_argument("-batch", "--batch-size", type=int,
                        help="Batch size. If not provided, it will increase linearly from 1 to the number of datapoints.")


