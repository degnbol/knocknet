#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch as tc
from utilities import argument_parsing as argue2
from degnlib.degnutil import (array_util as ar, read_write as rw, argument_parsing as argue, input_output as io,
                              pandas_util as panda, torch_util as torch)
import configurations as config
from knocknet import Knocknet, main
import logging
np.set_printoptions(suppress=False)


class Ebertorch(Knocknet):
    
    # static and constant
    weight_keys = ['weight']
    mask_keys = ['mask']
    data_keys = ['ko', 'gene', 'tf_ko', 'pk_ko']
    
    
    def __init__(self):
        super().__init__()
        # W is the shared variable version of self.arrays['weight']
        self.W, self.n_pk, self.n_tf, self.model, self.model_pred, self.model_B = [None for _ in range(6)]
    
    
    # argparse

    def get_commandline_functions(self):
        """
        The parsers for the commands/functions available from commandline only
        :return: 
        """
        menus = {"run": self.get_parser()}
        return {**menus, **super().get_commandline_functions()}
    
    
    def get_menu_functions(self):
        """
        The parsers only used within the program to run all menu functions and settings
        :return: None
        """
        menus = {"read-arrays": self.get_read_arrays_parser(), "init": self.get_initialize_parser(), 
                 "check": self.get_check_parser(), "define-network": self.get_define_network_parser(),
                 "train": self.get_training_parser(), "predict": self.get_prediction_parser(),
                 "synth": self.get_synthesize_parser(), "B2W": self.get_B2W_parser()}
        return {**menus, **super().get_menu_functions()}
    
    
    def get_array_parser(self):
        parser = super().get_array_parser()
        parser.add_argument("-weights", "--weights", dest="name", action="append_const", const=self.weight_keys, default=[],
                            help="add weights to the list of arrays to use.")
        parser.add_argument("-masks", "--masks", dest="name", action="append_const", const=self.mask_keys, default=[],
                            help="add masks to the list of arrays to use.")
        return parser
    
    
    def get_read_arrays_parser(self):  
        """
        Parser that manages all the inputs to read all the necessary files for this network setup.
        :return: argparse.ArgumentParser 
        """
        parser = argparse.ArgumentParser(add_help=False, 
                                         description="Read in the necessary arrays to use in the theano network.")
        parser.set_defaults(function=self.read_arrays_function)
    
        parser.add_argument("-ko", "--ko", metavar="filename",
                            help="The filename for a file with a matrix of knockouts where each row is a datapoint. "
                                 "This should include both TFs and PKs, with TF rows before PK rows.")
        parser.add_argument("-pk-ko", "--pk-ko", metavar="filename",
                            help="The filename for a file with a matrix of PK knockouts where each row is a datapoint.")
        parser.add_argument("-tf-ko", "--tf-ko", metavar="filename",
                            help="The filename for a file with a matrix of TF knockouts where each row is a datapoint.")
        parser.add_argument("-gene", "--gene", metavar="filename",
                            help="The filename for a file with a matrix of gene expression levels relative to wild-type. "
                                 "Each row is a datapoint. ")
        
        return parser
    
    
    def get_initialize_parser(self):
        """
        :return: argparse.ArgumentParser 
        """
        parser = argparse.ArgumentParser(add_help=False,
                                         description="Initialize arrays for training, i.e. define arrays not read.")
        parser.set_defaults(function=self.initialize_function)

        return parser
    
    
    def get_check_parser(self):
        """
        :return: argparse.ArgumentParser 
        """
        parser = argparse.ArgumentParser(add_help=False,
                                         description="Check arrays (weights), are masks working?")
        parser.set_defaults(function=self.check_weights_function)

        return parser


    def get_define_network_parser(self):
        parser = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                         description="Parse arguments that define the network so it is ready for training and prediction.")
        parser.set_defaults(function=self.define_network_function)
        parser.add_argument("-tf-reg", "--tf-reg", type=float, default=0.0001, metavar="positive float",
                            help="Regularization strength on TF edges.")
        parser.add_argument("-pk-reg", "--pk-reg", type=float, default=0.001, metavar="positive float",
                            help="Regularization strength on TF edges.")
        argue2.regularization(parser)
        parser.add_argument("-n-pk", "--n-pk", type=int, help="Number of protein kinases. n_pk + n_tf = n_gene.")
        parser.add_argument("-n-tf", "--n-tf", type=int, help="Number of transcription factors. n_pk + n_tf = n_gene.")
        parser.add_argument("-B-diag", "--remove-B-diag", action="store_true",
                            help="Set flag to remove self connections in B matrix which corresponds to genes indirectly amplifying themselves.")
        parser.add_argument("-pos", "--positive-pk", action="store_true",
                            help="Set flag to force PK->protein edges to be positive.")
        parser.add_argument("-conf", "--conf", type=int, default=1, 
                            help="The configuration to use: 1, 2, or 3.")
        parser.add_argument("-nonlin", "--nonlin", action="store_true",
                            help="Set flag to add tanh nonlin to B.")
        parser.add_argument("-exp", "--exp", action="store_true",
                            help="Set flag to add use exp on X.")

        return parser

    
    def get_training_parser(self):
        parser = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                         description="Parse arguments that can describe how training should be performed.")
        parser.set_defaults(function=self.training_function)
        argue2.gradient_descent(parser)
        argue2.batch_size(parser)
        argue2.epoch(parser)
        argue2.n_print_training(parser)
        
        return parser


    def get_prediction_parser(self):
        """
        The parser that has arguments for prediction only.
        :return: 
        """
        parser = argparse.ArgumentParser(add_help=False,
                                         description="Run prediction given the network has been defined with trained weights.")
        parser.set_defaults(function=self.prediction_function)
        return parser
        
    
    def get_edge_parser(self):
        """
        Add an argument to the parent edge parser 
        so we don't have to write names of all the arrays we are interested in.
        :return: argparse.ArgumentParser
        """
        parser = super().get_edge_parser()
        parser.add_argument("-weight", "--weight", dest="name", action="append_const", const=["weight"],
                            default=[], help="Create all edges needed for a full network.")
        return parser
    
    
    def get_node_parser(self):
        """
        Add an argument to the parent node parser 
        so we don't have to write names of all the arrays we are interested in.
        :return: argparse.ArgumentParser
        """
        parser = super().get_node_parser()
        parser.add_argument("-net", "--network", dest="name", action="append_const", const=self.data_keys, default=[],
                            help="Create all edges needed for a full network.")
        return parser
    
    
    def get_synthesize_parser(self):
        parser = argparse.ArgumentParser(
            add_help=False, 
            description="Given edges for the net stored in self.arrays['weight'], "
                        "calculate node values iteratively until convergence or until stopped.")
        parser.set_defaults(function=self.synthesize_function)
        parser.add_argument("-tol", "--tolerance", type=float, default=1e-12,
                            help="How much different a value is before we say that they are the same and convergence is reached.")
        parser.add_argument("-its", "--iterations", type=int, default=10000, help="Upper limit for number of iterations to perform.")

        return parser


    def get_B2W_parser(self):
        parser = argparse.ArgumentParser(add_help=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                         description="Given a matrix B get the corresponding matrix W.")
        parser.set_defaults(function=self.B2W_function)
        argue2.gradient_descent(parser)
        argue2.epoch(parser)
        argue2.n_print_training(parser)

        return parser

    
    def get_parser(self):
        """
        Get all the needed arguments to run both reading, training and writing functionality in one go.
        :return: 
        """
        subparsers = [self.get_read_arrays_parser(), self.get_define_network_parser(), self.get_training_parser()]
        parser = argparse.ArgumentParser(add_help=False, parents=subparsers, conflict_handler='resolve',
                                         description="Ebernet. Read arrays, initialize, check weights, print info, define network, "
                                                     "train, predict, create node and edge tables, and write them to file.")
        parser.set_defaults(function=self.main_function)
        argue.force(parser)
        parser.add_argument("-thres", "--threshold", type=float, default=0.001,
                            help="The threshold for ignoring weak edge connections.")

        return parser
    
    
    # functions

    def main_function(self):
        print("read matrices")
        self.read_arrays_function()
        self.initialize_function()
        print("define network")
        self.define_network_function()
        self.check_weights_function()
        self.info_function()
        print("run training")
        self.training_function()
        print("run prediction")
        self.prediction_function()
        print("make edges and ndoes")
        command = "-net"
        self.node_function(argue.parse_args(self.get_node_parser(), command))
        if self.args.threshold: command += " -thres " + str(self.args.threshold)
        self.edge_function(argue.parse_args(self.get_edge_parser(), command))
        print("write edges and nodes")
        command = "edges nodes -path edges.csv nodes.csv -sep ,"
        if self.args.force: command += " --force"
        self.args = argue.parse_args(self.get_write_parser(), command)
        self.write_function()
    
    
    def read_arrays_function(self):
        """
        Read matrices if a path is given in parsed arguments.
        """
        def get_filename(key):
            # use what the user provided
            try: filename = getattr(self.args, key)
            except AttributeError: filename = None
            if filename is not None: return filename
            # otherwise we find default
            return key + config.array_suffix
        
        messages = ["trained weights matrices...", "weights matrix masks...", "KO datapoints..."]
        
        for keys, message in zip([self.weight_keys, self.mask_keys, self.data_keys], messages):
            io.log.info(message)
            for key in keys:
                if key in self.arrays:
                    io.log.info("array {} already read, skipping".format(key))
                else:
                    filename = get_filename(key)
                    if Path(filename).exists():
                        print("reading", key, filename)
                        self.arrays[key] = rw.read_array(filename)
        
        # use tf_ko and pk_ko if given instead of ko
        if "tf_ko" in self.arrays and "pk_ko" in self.arrays and "ko" not in self.arrays:
            self.arrays["ko"] = panda.concat([self.arrays["tf_ko"], self.arrays["pk_ko"]])
        
    
    def initialize_function(self):
        """
        Make sure arrays are set up correctly to use in the network.
        Unless quiet this will also print a few messages.
        """
        print("setting starting epoch to 0")
        config.epoch = 0
        self.initialize_weight()
        self.arrays['weight'] = self.mask(self.arrays['weight'])
        # not so necessary but let's add it for good measure
        self.arrays['mask'] = self.get_mask()
    
    
    def mask(self, weight):
        """
        Mask the weight.
        """
        # make mask matrix if not already loaded.
        # the masks work by being the starting point of the weights, 
        # the zero values cannot be trained since there is no gradient for a value of zero.
        weight = mask(weight)
        io.log.info("self connections removed (diagonal of weight matrix)")
        if "mask" in self.arrays:
            weight = mask(weight, self.arrays["mask"])
            io.log.info("mask applied")
        if "TF_mask" in self.arrays:
            weight = mask_TF(weight, self.arrays["TF_mask"])
            io.log.info("TF mask applied")
        if "PK_mask" in self.arrays:
            weight = mask_TF(weight, self.arrays["PK_mask"])
            io.log.info("PK mask applied")
        return weight
    
    
    def initialize_weight(self):
        """
        Initialize random values in weights if they are not already present
        """
        if 'weight' not in self.arrays:
            io.log.info("initializing random values in weight matrix")
            # using the masks here as the starting point effectively limiting which weights can be nonzero
            self.arrays['weight'] = weight(self.get_n_gene())
    
    
    def info_function(self):
        """
        Print some general info and quality checks
        """
        super().info_function()
        print("num PKs =", self.n_pk)
        print("num TFs =", self.n_tf)
        print("num genes =", self.get_n_gene())
        print("num datapoints =", self.get_n_knockouts())
        print("num parameters = %d" % self.get_n_parameters())
        if "gene" in self.arrays: print("gene shape:", self.arrays["gene"].shape)
        if "ko" in self.arrays: print("ko shape:", self.arrays["ko"].shape)
        if "weight" in self.arrays: print("weight shape:", self.arrays["weight"].shape)
    
    
    def check_weights_function(self):
        """
        Verify the quality of the weights arrays.
        """
        # check weights
        zeros_index = self.get_mask() == 0
        fraction_is_zero = panda.sum(panda.index(self.arrays['weight'], zeros_index) == 0) / panda.sum(zeros_index)
        level = logging.ERROR if fraction_is_zero < 1 else logging.INFO
        io.log.log(level, "values that are zero when supposed to = {:.2f} %".format(fraction_is_zero.item() * 100))


    def define_network_function(self):
        reg = {"l1": ar.l1, "mm": ar.michaelis_menten}[self.args.regularization]
        self.parse_n_tf_pk()
        self.set_W()
        self.model = model(self.n_tf, self.n_pk, self.W, self.args.tf_reg, self.args.pk_reg, reg, 
                           self.args.remove_B_diag, self.args.positive_pk, self.args.conf, self.args.nonlin)
        self.model_pred = model_pred(self.n_tf, self.n_pk, self.W, self.args.remove_B_diag, self.args.conf, self.args.nonlin, self.args.exp)
        if "B" in self.arrays:
            self.model_B = model_B(self.arrays['B'], self.n_tf, self.n_pk, self.W, self.args.tf_reg, self.args.pk_reg, 
                                   reg, self.args.remove_B_diag, self.args.positive_pk, self.args.conf, self.args.nonlin)
        

    def training_function(self):
        # manage args
        assert self.arrays['gene'].shape == self.arrays['ko'].shape
        assert self.arrays['weight'].shape[0] == self.arrays['gene'].shape[0], \
            "weight: {}, gene: {}".format(self.arrays['weight'].shape, self.arrays['gene'].shape)
        if not self.args.batch_size: self.args.batch_size = self.get_n_knockouts()

        inputs = self.arrays['ko'], self.arrays['gene']
        optimizer = torch.parse_optim(self.args.gradient_descent)([self.W])
        outputs = torch.train_batch(self.model, inputs, optimizer, self.args.epochs, self.args.batch_size, self.args.prints, config.epoch)
        self.arrays["weight"] = torch.toarray(self.W)
        # I don't want the remove diag arg here because it will be another input arg for the function. 
        # If you don't want diag, just imagine it is not there when viewing the B
        _B = B(self.W, I_TF(self.n_tf, self.n_pk), I_PK(self.n_tf, self.n_pk))
        self.arrays["B"] = torch.toarray(_B)
        
        # update current epoch for continued training
        config.epoch += self.args.epochs        
        
        if "training" in self.arrays:
            self.arrays["training"] = pd.concat((self.arrays["training"], outputs))
        else:
            self.arrays["training"] = outputs


    def prediction_function(self):
        """
        Perform prediction given a trained network
        """
        assert self.arrays['gene'].shape == self.arrays['ko'].shape
        assert self.arrays['weight'].shape[0] == self.arrays['gene'].shape[0], \
            "weight: {}, gene: {}".format(self.arrays['weight'].shape, self.arrays['gene'].shape)

        pred = self.model_pred(self.arrays['ko'], self.arrays['gene'])
        self.arrays["gene_pred"] = torch.toarray(pred)
    
    
    def synthesize_function(self):
        """
        Given knockouts and edges for the net, calculate node values iteratively until convergence or until stopped.
        This function is similar to predict, except it keeps going and assumes the given weights are true.
        :return: 
        """

        # synthesize knockouts as gaussian with mean=-4, std=1
        self.arrays["gene"] = self.arrays['ko'] * np.random.normal(-4, size=self.arrays['ko'].shape)
        diffs = []
        for i in range(self.args.iterations):
            last = self.arrays["gene"]
            self.arrays["gene"] = torch.toarray(self.model_pred(self.arrays['ko'], self.arrays["gene"]))
            diff = abs(self.arrays["gene"] - last).mean()
            diffs.append(diff)
            if diff < self.args.tolerance:
                io.log.info("Mean changes: " + str(np.asarray(diffs)))
                io.log.info("Reached convergence")
                return
            elif diff > 1e10:
                io.log.info("Mean changes: " + str(np.asarray(diffs)))
                io.log.warning("Diverges")
                # we don't keep gene matrix that has diverged
                del self.arrays["gene"]
                return
        io.log.info("Mean changes: " + str(np.asarray(diffs)))
        io.log.warning("Reached max iterations")

    
    def B2W_function(self):
        # manage args
        assert self.arrays['B'].shape == self.arrays['weight'].shape
        
        optimizer = torch.parse_optim(self.args.gradient_descent)([self.W])
        outputs = torch.train(self.model_B, [], optimizer, self.args.epochs, self.args.prints, config.epoch)
        self.arrays["weight"] = torch.toarray(self.W)
        
        # update current epoch for continued training
        config.epoch += self.args.epochs
        
        if "training_B2W" in self.arrays:
            self.arrays["training_B2W"] = pd.concat((self.arrays["training_B2W"], outputs))
        else:
            self.arrays["training_B2W"] = outputs

    # methods
    
    
    def parse_n_tf_pk(self):
        self.set_n_tf(self.args.n_tf)
        self.set_n_pk(self.args.n_pk)
        # fall back on finding it from tf_ko and pk_ko files
        if not self.n_tf:
            try: self.n_tf = self.arrays["tf_ko"].shape[0]
            except KeyError:
                raise argparse.ArgumentTypeError("n_tf could not be determined")
        if not self.n_pk:
            try: self.n_pk = self.arrays["pk_ko"].shape[0]
            except KeyError:
                raise argparse.ArgumentTypeError("n_pk could not be determined")
    
    # setters
    
    def set_n_pk(self, val):
        """
        Set n_pk and if possible n_tf using n_pk
        """
        if val is None: return
        self.n_pk = val
        if self.n_tf is None:
            self.set_n_tf(self.get_n_gene() - val)
    
    
    def set_n_tf(self, val):
        """
        Set n_pk and if possible n_tf using n_pk
        """
        if val is None: return
        self.n_tf = val
        if self.n_pk is None:
            self.set_n_pk(self.get_n_gene() - val)
    
    
    def set_W(self, key='weight'):
        """
        Prepare the tensor W for defining the network.
        :param key: 
        :return: 
        """
        self.W = torch.tensor(self.arrays[key], requires_grad=True)
    
    
    # getters
    
    def get_mask(self):
        return self.mask(np.ones(self.arrays['weight'].shape))
    
    
    def get_n_gene(self):
        """
        Get the number of genes that are measured
        :return: int 
        """
        try: return self.arrays['gene'].shape[0]
        except KeyError:
            try: return self.arrays['ko'].shape[0]
            except KeyError:
                return self.arrays['B'].shape[0]
    
    
    def get_n_knockouts(self):
        """
        Get the number of datapoints (knockouts)
        :return: int 
        """
        try: return self.arrays['ko'].shape[1]
        except KeyError: return self.arrays['gene'].shape[1]
    
    
    def get_n_parameters(self):
        """
        Count number of trainable parameters by summing over all nonzero values in all masks.
        :return: int
        """
        return panda.sum(self.get_mask())


def I_TF(n_TF, n_PK):
    """
    Assuming nodes are sorted to have TF and then PK we get I_TF which is the mask for TF rows.
    :param n_TF: Number of TF
    :param n_PK: Number of PK
    :return: array with ones in diagonal for each TF and zeros for each PK
    """
    return np.diag([1] * n_TF + [0] * n_PK)
    

def I_PK(n_TF, n_PK):
    """
    Assuming nodes are sorted to have TF and then PK we get I_PK which is the mask for PK rows.
    :param n_TF: Number of TF
    :param n_PK: Number of PK
    :return: array with ones in diagonal for each PK and zeros for each TF
    """
    return np.diag([0] * n_TF + [1] * n_PK)


def weight(n):
    """
    Simply a matrix of random normal values where std decreases with size.
    :param n: size of both shapes of the array
    :return: array with gaussian distributed random values
    """
    return ar.fl(np.random.normal(scale=1. / n, size=(n, n)))


def mask(array, mask=None):
    """
    Remove diagonal in an array or use a masking array.
    :param array: array to edit.
    :param mask: optional mask to use, default is removing diagonal.
    :return: the given array now with zeros inserted according to masking.
    """
    if mask is None: np.fill_diagonal(array, 0)
    else: array[mask == 0] = 0
    return array


def mask_TF(weight, mask):
    """
    Disallow connections in weight matrix based on TF mask.
    It is assumed that values in weight matrix is ordered with TF first and PK thereafter (along axis 1).
    :param weight: matrix where some values will be set to zero
    :param mask: Mask that is used to set values to zero.
    :return: weight matrix with some masked values set to zero.
    """
    _weight = weight[:mask.shape[0], :mask.shape[1]]
    _weight[~mask] = 0
    weight[:mask.shape[0], :mask.shape[1]] = _weight
    return weight


def mask_PK(weight, mask):
    """
    Disallow connections in weight matrix based on PK mask.
    It is assumed that values in weight matrix is ordered with TF first and PK thereafter (along axis 1).
    :param weight: matrix where some values will be set to zero
    :param mask: Mask that is used to set values to zero.
    :return: weight matrix with some masked values set to zero.
    """
    _weight = weight[-mask.shape[0]:, -mask.shape[1]:]
    _weight[~mask] = 0
    weight[-mask.shape[0]:, -mask.shape[1]:] = _weight
    return weight


def B(W, I_TF, I_PK, remove_diag=False, conf=1, nonlin=False):
    """
    Get B from W
    :param W: shared variable 
    :param I_TF: 
    :param I_PK: 
    :return: W I_TF (2I - W I_PK)^-1
    :return: W I_TF (2I - 1/2 W I_PK W)^-1
    """
    I_TF = torch.tensor(I_TF)
    I_PK = torch.tensor(I_PK)
    I = tc.eye(W.shape[0], I_PK.shape[1])
    if conf==2:
        _B = W @ I_TF @ torch.inv(2 * I - W @ I_PK)
    elif conf == 3:
        _B = W @ I_TF @ torch.inv(2 * I - 1/2 * W @ I_PK @ W)
    else: # assume conf==1
        _B = W @ I_TF @ torch.inv(I - W @ I_PK)
    
    if nonlin:
        _B = tc.tanh(_B)
    # B cannot have values in the diagonal according to paper.
    # not sure if it should be removed or not. some indication it should
    if remove_diag: return torch.fill_diagonal(_B, 0)
    return _B


def C(ko, X):
    # X is gene measurements, ko masks for the knockouts
    return X * ko


def U_k(ko_k):
    return tc.diag(1 - ko_k)


def U(ko):
    """
    :param ko: 
    :return: matrix U where each column is the U_k, so no longer the diag matrix as in lit. 
    """
    return 1 - ko


def Ue_k(x_k, B_k, c_k, U_k):
    """
    Get the error for a single experiment
    :param x_k: 
    :param B_k: 
    :param c_k: 
    :param U_k: 
    :return: 
    """
    return (tc.eye(B_k.shape[0]) - U_k @ B_k) @ x_k - c_k


def UBX(X, W, I_TF, I_PK, ko, remove_diag=False, conf=1, nonlin=False, exp=False):
    """
    Get U_k @ B @ x for each (U_k,x) 
    :param X: columns of observations aka matrix
    :param W: trainable weights
    :param I_TF: 
    :param I_PK: 
    :param ko: 
    :return: 
    """
    _B = B(W, I_TF, I_PK, remove_diag, conf, nonlin)
    if exp: _BX = _B @ tc.exp(X)
    else: _BX = _B @ X
    return U(ko) * _BX


def UE(X, X_pred):
    """
    :param X: x_k column vectors aka X matrix
    :param X_pred: x_k column vectors aka X matrix
    :return: e_k error vectors aka E matrix
    """
    # isolating E in the expression makes this
    return X - X_pred


def x_k(x_k, B, c_k, U_k, e=None):
    """
    Get a prediction/next time step of gene expression x using gene expression x.
    :param x_k: node values
    :param B: edge matrix for direct effects
    :param c_k: intervention vector with the knockout value(s)
    :param U_k: mask matrix that removes effects onto genes that are knocked out
    :param e: optional error vector describing the general offset in data due to latent unknown variables and confounders.
    If it is used it should be the same e_k for all k.
    :return: x_k prediction that ideally should be the same as the given x_k
    """
    out = U_k @ B @ x_k + c_k
    if e is None: return out
    return out + U_k @ e


def X(BX, ko, X):
    """
    Get a prediction/next time step of gene expression x using gene expression x.
    :param BX: 
    :param ko: 
    :return: 
    """
    return BX + C(ko, X)


def loss(diff_tensor, weight=None, tf_reg=0, pk_reg=0, reg=ar.l1, n_tf=None):
    """
    Get loss with optional l-norm 1 included
    :param diff_tensor: error column vectors aka matrix. prediction minus target.
    :param weight: matrix describing weights which can be used for regularization
    :param tf_reg, pk_reg: coefficient (often called lambda) used on regularization
    :param reg: regularization function, default is l1-norm
    :param n_tf: 
    :return: list of losses, either [l2-norm, l2-norm] or [l2-norm + regularization, l2-norm]
    """
    if n_tf is None: n_tf = weight.shape[1]
    l2 = ar.l2(diff_tensor)
    if not tf_reg and not pk_reg or weight is None: return [l2, l2]
    regularization = tf_reg * reg(weight[:, :n_tf]) + pk_reg * reg(weight[:, n_tf:])
    return [l2 + regularization, l2]


def model(n_TF, n_PK, W, tf_reg, pk_reg, reg, remove_diag=False, positive_pk=False, conf=1, nonlin=False, exp=False):
    
    def _model(ko, x):
        # x and ko are assumed to have 1 experiment in a column and 1 gene in a row
        ko, x = torch.tensor(ko), torch.tensor(x)
        # make sure diagonal is zero
        _W = torch.fill_diagonal(W, 0)
        if positive_pk:
            # make sure PK->protein edges are positive
            _W = tc.cat((_W[:, :n_TF], torch.relu(_W[:, n_TF:])), dim=1)

        _BX = UBX(x, _W, I_TF(n_TF, n_PK), I_PK(n_TF, n_PK), ko, remove_diag, conf, nonlin, exp)
        X_pred = X(_BX, ko, x)
            
        return loss(UE(x, X_pred), W, tf_reg, pk_reg, reg, n_TF)
    
    return _model


def model_pred(n_TF, n_PK, W, remove_diag=False, conf=1, nonlin=False, exp=False):
    
    def _model(ko, x):
        ko, x = torch.tensor(ko), torch.tensor(x)
        _BX = UBX(x, W, I_TF(n_TF, n_PK), I_PK(n_TF, n_PK), ko, remove_diag, conf, nonlin, exp)
        return X(_BX, ko, x)
    
    return _model


def model_B(true_B, n_TF, n_PK, W, tf_reg, pk_reg, reg, remove_diag=False, positive_pk=False, conf=1, nonlin=False):
    """
    B -> W
    Given B we can get a model that describes the error to minimize in order to get W.
    :param true_B: a B matrix 
    :param n_TF: number of TFs
    :param n_PK: number of PKs
    :param W: torch trainable tensor
    :param lasso: coef for reg
    :param reg: 
    :param remove_diag: 
    :param positive_pk: 
    :return: 
    """
    true_B = torch.tensor(true_B)
    
    def _model():
        # make sure diagonal is zero
        _W = torch.fill_diagonal(W, 0)
        if positive_pk:
            # make sure PK->protein edges are positive
            _W = tc.cat((_W[:, :n_TF], torch.relu(_W[:, n_TF:])), dim=1)
        _B = B(_W, I_TF(n_TF, n_PK), I_PK(n_TF, n_PK), remove_diag, conf, nonlin)
        return loss(_B - true_B, W, tf_reg, pk_reg, reg, n_TF)
    
    return _model



if __name__ == '__main__':
    # instantiate a new Ebernet 
    main(Ebertorch())

