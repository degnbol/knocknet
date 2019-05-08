#!/usr/bin/env python3
# coding=utf-8
import random
import numpy as np
import scipy.integrate as spi
from degnlib.degnutil import array_util as ar, read_write as rw


class RegulatoryModule:
    
    @staticmethod
    def random_k(size):
        """
        :param size: int number of inputs so n_activators + n_deactivators
        :return: 
        """
        return np.random.uniform(0.01, 1, size=size)

    @staticmethod
    def random_n(size):
        """
        :param size: :param size: int number of inputs so n_activators + n_deactivators
        :return: 
        """
        return ar.normal_trunc(1, 10, 2, 2, size=size)
    
    @staticmethod
    def random_inhibitor(n_activators, n_deactivators):
        """
        if a module is overall an enhancer or inhibitor based on a number of activators and deactivators
        :return: bool
        """
        if n_activators == n_deactivators: return random.choice([False, True])
        return n_activators < n_deactivators
    
    def __init__(self, activators, deactivators, k=None, n=None, binds_as_complex=None, is_inhibitor=None):
        """
        :param activators: list of indexes referring to activators in the overall list of proteins 
        :param deactivators: 
        :param k: Dissociation constants k
        :param n: Hill coefficients for the regulators (activators and deactivators)
        :param binds_as_complex: 
        """
        self.n_activators = len(activators)
        self.n_deactivators = len(deactivators)
        self.inputs = list(activators) + list(deactivators)
        self.k = k
        self.n = n
        self.binds_as_complex = binds_as_complex
        self.is_inhibitor = is_inhibitor
    
    def initialize_random(self, enhance_overall=False):
        """
        If a setting is not set for this module it will here be set randomly.
        :param enhance_overall: bool if regulatory modules should be enhancing genes overall more than inhibiting.
        If True, this will modify the sign of some edges onto inhibiting regulatory units, so the given signed adjacency matrix 
        will have some of its negative signs positive if the edges are calculated using the gene and network edges functions.
        """
        if self.k is None:
            self.k = self.random_k(len(self.inputs))
        if self.n is None:
            self.n = self.random_n(len(self.inputs))
        if self.binds_as_complex is None:
            self.binds_as_complex = random.choice([False, True])
        if self.is_inhibitor is None:
            self.is_inhibitor = self.random_inhibitor(self.n_activators, self.n_deactivators)
            # if we turn out to be an inhibitor, we reverse all inputs
            # so what was called a repressor before will still be a repressor of the gene by being an activator of this
            # inhibiting regulatory unit
            if self.is_inhibitor and not enhance_overall:
                self.inputs = self.inputs[self.n_activators:] + self.inputs[:self.n_activators]
                self.n_activators, self.n_deactivators = self.n_deactivators, self.n_activators
                
    
    def mean_activation(self, a):
        """
        Return mean activation by this regulatory module given its inputs that are in "a".
        :param a: 1D array of concentrations of all active TF proteins
        :return: float mean regulator activation of its target gene
        """
        chi = (a[self.inputs] / self.k) ** self.n
        prod_active = np.prod(chi[:self.n_activators])
        if self.binds_as_complex:
            # if it is a complex, there are three states of the module,
            # either the activated complex is bound, the deactivated complex is bound, or it is not bound

            # activated complex bound
            denominator = 1 + prod_active
            if self.n_deactivators > 0:
                denominator += np.prod(chi)
        else:
            denominator = np.prod(1 + chi)
            
        return prod_active / denominator



class Gene:
    
    _weak_activation = 0.25


    @staticmethod
    def random_modules(input_nodes, input_edges, enhance_overall=False):
        """
        :param input_nodes: int 1D array of indexes in the overall list of proteins for the TFs controlling this gene
        :param input_edges: int 1D array of the edge value for the inputs, if negative it has a repressing effect
        :param enhance_overall: see RegulatoryModule.initialize_random
        :return: list of regulatory module instances
        """
        n_inputs = len(input_nodes)
        # distribute the nodes randomly into modules where some might have 1, some might have multiple nodes
        max_modules = n_inputs
        module_indexes = [[] for _ in range(max_modules)]
        for i in range(n_inputs):
            module_indexes[random.randint(0, n_inputs-1)].append(i)
        # don't make empty modules
        module_indexes = list(filter(None, module_indexes))
        
        modules = []
        for indexes in module_indexes:
            nodes, edges = input_nodes[indexes], input_edges[indexes]
            # if there was by accident any edges with value 0 they are filtered out by the strict less and greater than
            module = RegulatoryModule(nodes[edges > 0], nodes[edges < 0])
            module.initialize_random(enhance_overall)
            modules.append(module)
        
        return modules

    @staticmethod
    def random_alpha(modules):
        """
        :param modules: list of modules for which to make random alpha
        :return: 1D array of length 2^n_modules 
        """
        n_modules = len(modules)
        # the effect on alpha_0 of each module individually
        # set the difference in gene activation due to any module alone
        delta_activation = Gene._random_delta_activation(n_modules)
        
        is_inhibitors = np.asarray([m.is_inhibitor for m in modules])
        n_inhibitors = sum(is_inhibitors)
        
        # Set alpha0, the basal transcription rate
        if n_modules == 0:  # no inputs means alpha is the basal level, alpha0
            return np.asarray([1])
        # only inhibitors
        elif n_modules == n_inhibitors:
            alpha0 = 1
        # only activators
        elif n_inhibitors == 0:
            alpha0 = Gene._random_low_basal_rate().item()
        # there are enhancers and inhibitors
        else:
            alpha0 = Gene._random_medium_basal_rate().item()


        # Compute the max positive and negative difference in gene activation, 
        # i.e., when all enhancers / inhibitors are active

        delta_activation[is_inhibitors] *= -1
        delta_enhancer = delta_activation[~is_inhibitors]
        delta_inhibitor = delta_activation[is_inhibitors]
        
        # make sure that the activation goes at least up to 1 in the maximally activated state 
        # if there is at least one activator
        if n_modules > n_inhibitors and alpha0 + sum(delta_enhancer) < 1:
            # increase the smallest delta_activation so that: alpha0 + sum(delta_enhancer) = 1
            delta_enhancer[np.argmin(delta_enhancer)] += 1 - alpha0 - sum(delta_enhancer)
            # update delta_activation to the change
            delta_activation[~is_inhibitors] = delta_enhancer

        # make sure that the activation falls within [0 weakActivation] in the maximally repressed state 
        # if there is a at least one repressor
        if n_inhibitors and alpha0 + sum(delta_inhibitor) > Gene._weak_activation:
            # increase the weakest delta_activation so that: (alpha0 + sum(delta_inhibitor)) in [0 weakActivation]
            delta_inhibitor[np.argmax(delta_inhibitor)] += - alpha0 - sum(delta_inhibitor) + Gene._random_low_basal_rate()
            # update delta_activation to the change
            delta_activation[is_inhibitors] = delta_inhibitor

        # Set the alpha for all possible states
        # State s is interpreted as a binary number, bit k indicates whether module k is active (True) or inactive (False) in this state. 
        # State 0 (alpha0) has already been set
        module_index = (ar.binary(i, n_modules) for i in range(2 ** n_modules))
        alpha = np.asarray([alpha0 + np.sum(delta_activation[idx]) for idx in module_index])
        return np.clip(alpha, 0, 1)

    @staticmethod
    def _random_delta_activation(size):
        return ar.normal_trunc(Gene._weak_activation, 1, size=size)

    @staticmethod
    def _random_low_basal_rate():
        return ar.normal_trunc(0, Gene._weak_activation, 0, 0.05)

    @staticmethod
    def _random_medium_basal_rate():
        return ar.normal_trunc(Gene._weak_activation, 1 - Gene._weak_activation, 0.05)


    def __init__(self, modules, alpha):
        """
        Create new gene.
        :param modules: list of regulatory modules controlling this gene.
        :param alpha: 
        """
        self.modules = modules
        self.alpha = alpha
        # if we are the special case of gene where there is no input proteins the transcription is always at its max
        if len(modules) == 0:
            self.f = lambda a: 1


    def f(self, a):
        """
        :param a: 1D array of active part of all TF proteins
        :return: 
        """
        # get mean activation of each regulatory module
        mean_activation = np.asarray([module.mean_activation(a) for module in self.modules])
        # get P{state} for all states, each state is a unique combination of modules
        module_index = (ar.binary(i, len(self.modules)) for i in range(2 ** len(self.modules)))
        p = [mean_activation[idx].prod() * (1 - mean_activation[~idx]).prod() for idx in module_index]
        return sum(self.alpha * np.asarray(p))


    def edges(self, n_tf):
        """
        Get the edge strength for each TF input onto this gene.
        :param n_tf: size of the output vector, number of TFs
        :return: 1D array with edge values inserted at appropriate indexes and zeros for the rest.
        """
        out = np.zeros(n_tf)
        basal = self.f(np.zeros(n_tf))
        for module in self.modules:
            for inp in module.inputs:
                out[inp] = self.f(ar.invwhere(inp, n_tf, dtype=float)) - basal
        return out

  

class Network:
    
    epsilon = 1e-10


    @staticmethod
    def random_c(W):
        """
        c is the balance between a phosphorylated TF and the unphosphorylated version being the active one.
        Active as in it regulates its target gene, be it enhancing it or inhibiting it.
        We are currently saying a given TF's state of being active is the same for all target genes.
        :param W: 2D array of PK->protein edges to make sure that c is only 1 for proteins that *can* be phosphorylated.
        :return: c value for each TF. 
        0 and 1 for unphosphorylated and phosphorylated is the active version respectively.
        """
        n_gene, n_pk = W.shape
        n_tf = n_gene - n_pk
        c = np.random.choice([0, 1], size=n_tf)
        never_phosphorylated = np.all(W[:n_tf, :] == 0, axis=1)
        c[never_phosphorylated] = 0
        return c

    @staticmethod
    def random_genes(adjacency_matrix, enhance_overall=False):
        """
        Return a list of gene objects created randomly and connected by TF edges specified in the given weight matrix.
        :param adjacency_matrix: weight matrix showing the edges from TF protein to all proteins (both TF and PK).
        The index [i,j] indicates the edge from TF j to protein i. 
        Only the sign is used, -1 for repressor, 0 for no influence, 1 for activator.
        This means if both edges with TF and PK as source are in the same weight matrix, there should be performed indexing before use.
        :param enhance_overall: see RegulatoryModule
        :return: list of gene instances
        """
        genes = []
        for row in adjacency_matrix:
            nodes = np.nonzero(row != 0)[0]
            modules = Gene.random_modules(nodes, row[nodes], enhance_overall)
            genes.append(Gene(modules, Gene.random_alpha(modules)))
        return genes

    @staticmethod
    def random_half_life(size):
        return ar.normal_trunc(5, 50, size=size)

    @staticmethod
    def random_decay_rate(size):
        return np.log(2) / Network.random_half_life(size)
    
    
    def __init__(self, genes, c, W):
        """
        Create a new gene network for simulation of transcription, translation and phosphorylation (or other activation).
        :param genes: list of Gene instances. 
        :param c: list of c values for each TF describing if its phosphorylated or unphosphorylated state is the one participating in gene regulation.
        :param W: 2D array weight describing the edges from PK to all proteins. 
        All values in W are positive. They can be seen as the rate of transfer from the kinase for a specific receiver 
        or alternatively as the rate of the phosphatase that receives the phosphor.
        """
        self.genes = genes
        self.c = c
        self.W = W
        self.n_gene = len(genes)
        self.n_tf = len(c)
        self.n_pk = self.n_gene - self.n_tf
        assert W.shape == (self.n_gene, self.n_pk)
        self.max_transcription, self.max_translation, self.mRNA_degradation, self.protein_degradation, \
        self.phosphorylation_degradation = [None for _ in range(5)]
    
    
    def set_random_rates(self):
        """
        Set random half-lives for this gene's products. In the non-dimensionalized
        model, max_ = delta_ and maxTranslation_ = deltaProtein_. We have exponential
        decay, the half-life and the decay rate are thus related by:
        t_1/2 = ln(2) / delta
        delta = ln(2) / (t_1/2)
        """
        self.max_transcription = self.mRNA_degradation = self.random_decay_rate(self.n_gene)
        self.max_translation = self.protein_degradation = self.random_decay_rate(self.n_gene)
        self.phosphorylation_degradation = self.random_decay_rate(self.n_gene)

    
    def initial_phi(self):
        """
        Get the initial values for phi, the phosphorylated part of y.
        Phi is needed for setting initial x and x is needed for setting inital y.
        :return: 
        """
        return np.random.rand(self.n_gene)
    

    def initial_x(self, phi_tf):
        """
        Get initial values for mRNA.
        It is estimated as the concentration of the mRNA without regulation.
        0 = dx/dt = m*f(a) -delta*x_i  =>  x_i = m*f(a) / delta
        where y=0
        :param phi_tf: 1D array with the levels of phosphorylated TF at initial conditions.
        :return: x at initial condition
        """
        y_tf = np.zeros(self.n_tf)
        return self.max_transcription * self._f(self.a(phi_tf, y_tf)) / self.mRNA_degradation
    
    
    def inital_y(self, x):
        """
        Get initial values for protein.
        It is estimated as the concentration of the proteins without regulation.
        0 = mTranslation*x_i - deltaProt*y_i  =>  y_i = mTranslation*x_i / deltaProt
        :param x: x at initial conditions
        :return: y at initial condition
        """
        return self.max_translation * x / self.protein_degradation


    def initial_xyphi(self):
        """
        Get initial values for x, y, phi as a single vector with length 3 * n_gene
        :return: 1D array
        """
        phi = self.initial_phi()
        x = self.initial_x(phi[:self.n_tf])
        y = self.inital_y(x)
        return np.concatenate((x, y, phi))
        

    def a(self, phi_tf, y_tf):
        """
        The active part of TFs.
        :param phi_tf: 1D array phi subset that only has TFs
        :param y_tf: 1D array y subset that only has TFs
        :return: 1D array a
        """
        # from a = c phi + (1 - c) phi_tilde, phi + phi_tilde = y
        return (2 * self.c + 1) * phi_tf + (1 - self.c) * y_tf

    def _f(self, a):
        return np.asarray([gene.f(a) for gene in self.genes])

    def dxdt(self, a, x):
        """
        Return the differential x wrt. t to get a small change in x.
        :param a: active part of TFs
        :param x: all mRNA levels
        :return: 1D array dx/dt
        """
        return self.max_transcription * self._f(a) - self.mRNA_degradation * x

    def dydt(self, x, y):
        """
        Return the differential y wrt. t.
        :param x: 1D array mRNA amounts
        :param y: 1D array protein amounts
        :return: 1D array dy / dt
        """
        return self.max_translation * x - self.protein_degradation * y

    def dphidt(self, phi, y):
        """
        Return the differential phi wrt. t to get a small change in phi.
        :param phi: 1D array the phosphorylated part of y
        :param y: 1D array the overall amount of protein y = (phi + phi_tilde)
        :return: 1D array d phi / dt
        """
        return self._g(phi, y) - self.phosphorylation_degradation * phi

    def _g(self, phi, y):
        """
        The function describing how phi is affected by other phis (phosphorylated proteins) and y (all proteins in general).
        It is sort of a counterpart to the f function.
        :param phi: 1D array of all phosphorylated kinases/phosphatases
        :param y: 1D array of all kinases/phosphatases
        :return: 
        """
        # assuming phi is sorted with TF first and PK after
        return (self.W @ phi[self.n_tf:]) * (1 - phi / y)
    
    def dxyphidt(self, xyphi, _):
        """
        Return all derivatives as a single vector given all variables as a single vector.
        :param xyphi: x, y, phi as single vector
        :param _: ignored parameter that ODE solvers uses for time if the derivatives were functions of time.
        :return: dx/dt, dy/dt, d phi/dt as single vector
        """
        xyphi[xyphi < self.epsilon] = self.epsilon
        x, y, phi = xyphi[:self.n_gene], xyphi[self.n_gene:2*self.n_gene], xyphi[2*self.n_gene:]
        return np.concatenate((self.dxdt(self.a(phi[:self.n_tf], y[:self.n_tf]), x), self.dydt(x, y), self.dphidt(phi, y)))
    
    
    def xyphi(self, t, initial_xyphi=None):
        """
        Get x, y, phi as single vector at time(s) t found using scipy.integrate.odeint.
        :param t: number or iterable of numbers for the time points
        :param initial_xyphi: optional initial conditions to set for x, y, phi.
        If not given they will be set automatically which will have random variation each time.
        with True indicating a gene is transcribed and False otherwise.
        :return: x, y, phi as single vector
        """
        if initial_xyphi is None: initial_xyphi = self.initial_xyphi()
        _xyphi = spi.odeint(self.dxyphidt, initial_xyphi, t)
        assert not np.any(np.isnan(_xyphi)), "NaNs produced"
        _xyphi[_xyphi < self.epsilon] = self.epsilon
        return _xyphi

    
    def xyphi_masked(self, t, transcription_mask, initial_xyphi=None):
        """
        Get x, y, phi as single vector at time(s) t found using scipy.integrate.odeint.
        :param t: number or iterable of numbers for the time points.
        :param transcription_mask: 2D array where each ROW is a mask for transcription.
        1s means the gene is transcribed as normal and 0s means they are turned off from transcription.
        :param initial_xyphi: optional initial conditions to set for x, y, phi.
        If not given they will be set automatically which will have random variation each time.
        with True indicating a gene is transcribed and False otherwise.
        :return: 3D array with first axis mask, second axis time, and third axis node index 
        for vectors of x, y, phi in that order.
        """
        if initial_xyphi is None: initial_xyphi = self.initial_xyphi()
        wildtype_transcription = self.max_transcription
        xyphi = []
        for mask_row in transcription_mask:
            self.max_transcription = wildtype_transcription.copy()
            self.max_transcription[~mask_row] = 0
            xyphi.append(self.xyphi(t, initial_xyphi))
        # reset to wildtype
        self.max_transcription = wildtype_transcription
        return np.asarray(xyphi)
    
    
    @ staticmethod
    def x_y_phi(xyphi):
        """
        Given an array containing x, y, phi concatenated along the last axis 
        split it to get arrays with x, y, phi separately
        :param xyphi: array with x, y, phi along the last axis, assumed to be in equal amounts.
        :return: tuple of 3 arrays of same shape except the last dimension that will be a third of before.
        """
        n = xyphi.shape[-1] // 3
        return xyphi[..., :n], xyphi[..., n:2*n], xyphi[..., 2*n:]
    
    
    def tf_edges(self):
        """
        Get an adjacency matrix from the network with its TF->gene edges as signed floats
        :return: 2D array where the values in row i represent all the edges onto gene i
        """
        return np.asarray([gene.edges(self.n_tf) for gene in self.genes])
    
    
    def pk_edges(self):
        """
        Get an adjacency matrix for the network with its PK->gene edges as signed floats
        :return: 2D array where the values in row i represent all the PK->protein i edges
        """
        return self.W
    
    
    def edges(self):
        return np.concatenate((self.tf_edges(), self.pk_edges()), axis=1)



n_tf, n_pk = 10, 3
n_gene = n_tf + n_pk
knockout = np.eye(n_gene, dtype=bool)

tf_adj = np.random.choice([-1, 0, 1], p=[0.1, 0.8, 0.1], size=(n_gene, n_tf))
pk_adj = np.random.rand(n_gene, n_pk)
pk_adj[np.random.choice([False, True], p=[0.1, 0.9], size=(n_gene, n_pk))] = 0
# tf_adj = np.zeros((n_gene, n_tf))
# pk_adj = np.zeros((n_gene, n_pk))
# tf_adj[4, 3] = 1

net = Network(Network.random_genes(tf_adj, False), Network.random_c(pk_adj), pk_adj)
net.set_random_rates()
xyphi_initial = net.initial_xyphi()
t = [0, 1000]
xyphi_wt = net.xyphi(t, xyphi_initial)
xyphi_ko = net.xyphi_masked(t, ~knockout.T, xyphi_initial)
xyphi_logFC = ar.logFC(xyphi_wt, xyphi_ko)
x_logFC, _, _ = Network.x_y_phi(xyphi_logFC)
change = abs(np.diff(xyphi_logFC, axis=1)).mean(axis=(0, 2))[::2]


edges = net.edges()
x = x_logFC[:, -1, :].T
rw.write_array(edges, "data/test_gnw/edges.mat")
rw.write_array(x, "data/test_gnw/gene.mat")

