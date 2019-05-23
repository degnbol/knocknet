#!/usr/bin/env python3
import argparse
import numpy as np
from knocknet import main
from ebertorch import Ebertorch
import gnw
from degnlib.degnutil import input_output as io
np.set_printoptions(suppress=False)


class Gnwnet(Ebertorch):
    
    
    # argparse
    
    def get_synthesize_parser(self):
        parser = argparse.ArgumentParser(
            add_help=False, 
            description="Synthesize gene reads using custom GNW. "
                        'Saves edges to "edges" and reads to "gene". '
                        'Uses ko if among the arrays.')
        parser.set_defaults(function=self.synthesize_function)
        parser.add_argument("adjacency", help="Unsigned edges for nodes")
        parser.add_argument("n_pk", type=int, help="Number of PK")
        
        return parser
    
    
    # functions
    
    
    def synthesize_function(self):
        adjacency = self.arrays[self.args.adjacency].astype(float)
        adjacency = gnw.sign_adjacency(adjacency, self.args.n_pk)
        # make PK edges from 0.5 to 1.0
        # adjacency[:, -self.args.n_pk:] *= np.random.uniform(0.5, 1, (adjacency.shape[0], self.args.n_pk))
        knockout = self.arrays["ko"] if "ko" in self.arrays else None
        self.arrays["edges"], self.arrays["gene"] = gnw.synthesize(adjacency, self.args.n_pk, knockout)
        io.log.debug("we fill the diag of edges with zeros since self edges are not considered.")
        np.fill_diagonal(self.arrays["edges"], 0)



if __name__ == '__main__':
    # instantiate a new Ebernet 
    main(Gnwnet())

