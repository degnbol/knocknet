#!/usr/bin/env python3
import argparse
import numpy as np
from knocknet import main
from ebertorch import Ebertorch
import gnw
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
        adjacency = gnw.sign_adjacency(self.arrays[self.args.adjacency], self.args.n_pk)
        knockout = self.arrays["ko"] if "ko" in self.arrays else None
        self.arrays["edges"], self.arrays["gene"] = gnw.synthesize(adjacency, self.args.n_pk, knockout)



if __name__ == '__main__':
    # instantiate a new Ebernet 
    main(Gnwnet())

