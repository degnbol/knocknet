#!/usr/bin/env python3
import math
import time
import numpy as np
import pandas as pd
import theano as th
from utilities import array_util as ar, gradient_descent as gd, design as de
from degnlib.degnutil import string_util as st, math_util as ma

"""
This script is for neural network methods, e.g. code for batch sizes and train procedures.
"""


def yield_batch(*data, batch_size=1):
    """
    Yield a batch one at a time from net.
    :param data: a list of net collections. 
    Each net collection has dimensions m x n, 
    where m is the number of datapoints and n is the number of features for that specific net collection.
    :param batch_size: 
    :return: a generator for batches
    """
    n_datapoints = len(data[0])
    for arg in data:
        assert len(arg) == n_datapoints, "There is different number of datapoints among the net collections."
    
    indexes = np.arange(n_datapoints)
    np.random.shuffle(indexes)
    for i in range(0, n_datapoints, batch_size):
        index = indexes[i:i+batch_size]
        batches = [np.asarray(arg)[index] for arg in data]
        yield tuple(batches)


def training_function(inputs, weights, prediction, target, gradient_descent, lasso):
    """
    Define a theano training function for a defined network with given theano variables.
    :param inputs: list of theano variables that are input into a defined network
    :param weights: list of theano variables that are weight matrices in a defined network
    :param prediction: theano variable to predict
    :param target: theano variable to compare the prediction to
    :param gradient_descent: string name of the gradient descent to use, e.g. "adam" or "sgd"
    :param lasso: float lasso coefficient
    :return: theano training_function function
    """
    cost = MSE = ar.MSE(prediction, target)
    if lasso: cost += ar.lasso_cost(weights, lasso)
    updates = gd.updates[gradient_descent](cost=cost, params=weights)
    return th.function(inputs=inputs + [target], outputs=[prediction, cost, MSE], updates=updates, allow_input_downcast=True)


def prediction_function(inputs, prediction):
    """
    Get a theano prediction function
    :param inputs: list of theano variables that are the inputs of the network
    :param prediction: theano variable(s) to predict
    :return: theano function for prediction
    """
    return th.function(inputs=inputs, outputs=prediction, allow_input_downcast=True)


def train(train_function, inputs, target, start_epoch=0, epochs=100, n_prints=100, batch_size=None):
    """
    Perform the train loop given a train function and all the relevant net
    :param train_function: theano training function
    :param inputs: net given as inputs to the network, e.g. list of arrays
    :param target: the target net, e.g. an array
    :param start_epoch: the starting epoch to count from
    :param epochs: number of times the entire dataset is reused
    :param n_prints: number of times to print status
    :param batch_size: number of datapoints used at a time. 
    If not provided, it will increase from 1 to max through train.
    :return: None
    """
    # check inputs
    assert isinstance(inputs, list)
    # force pandas to numpy
    as_numpy = False
    if as_numpy:
        for i, input in enumerate(inputs):
            try: inputs[i] = input.values
            except AttributeError: pass
        try: target = target.values
        except AttributeError: pass
    
    # check error at epoch zero
    print("Std before training = %.6f" % math.sqrt(train_function(*inputs, target)[-1]))
    
    mses, outputs = [], []
    print_epochs = np.linspace(start_epoch, start_epoch+epochs, n_prints, endpoint=False).round()
    start_time = time.time()
    
    for epoch in range(start_epoch, start_epoch+epochs):
        progress = ma.lerp_inverse(start_epoch, start_epoch+epochs, epoch)
        output = {
            "epoch": epoch,
            "batch": ma.lerp_int(1, len(target), progress) if batch_size is None else batch_size
                  }
        
        # train on each batch
        for batch in yield_batch(*inputs, target, batch_size=output["batch"]):
            _, _, mse = train_function(*batch)
            mses.append(mse)
        
        # time to print status
        if output["epoch"] in print_epochs:
            output["std"] = np.sqrt(mses).mean()
            output["time"] = time.time() - start_time
            outputs.append(output)
            mses = []
            _print_train(output)
            
    return pd.DataFrame(outputs)


def train_std(train_functions, inputs, target, weights, start_epoch=0, epochs=100, n_prints=100, batch_size=None):
    """
    Perform the train loop given a train function and all the relevant net
    :param train_functions: theano training functions
    :param inputs: net given as inputs to the network, e.g. list of arrays
    :param target: the target net, e.g. an array
    :param weights: list of list of shared theano variables holding the weights
    :param start_epoch: the starting epoch to count from
    :param epochs: number of times the entire dataset is reused
    :param n_prints: number of times to print status
    :param batch_size: number of datapoints used at a time. 
    If not provided, it will increase from 1 to max through train.
    :return: None
    """
    reps = len(train_functions)
    # check error at epoch zero using the last one as a random choice
    print("Std before training = %.6f" % math.sqrt(train_functions[-1](*inputs, target)[-1]))

    mses, outputs = [[] for _ in range(reps)], []
    start_time = time.time()
    
    for epoch in range(start_epoch, start_epoch + epochs):
        progress = ma.lerp_inverse(start_epoch, epochs, epoch)
        output = {"batch": ma.lerp_int(1, len(target), progress) if batch_size is None else batch_size}

        # train on each batch on each repetition
        batch_generators = [yield_batch(*inputs, target, batch_size=output["batch"]) for _ in range(reps)]
        for batches in zip(*batch_generators):
            for i, batch in enumerate(batches):
                _, _, mse = train_functions[i](*batch)
                mses[i].append(mse)

        # time to print status
        if epoch % (epochs / n_prints) == 0:
            output = {
                **output,
                "epoch": epoch,
                "cost std": np.sqrt(mses).mean(),
                "time": time.time() - start_time,
                "rep std 1": ar.std_across([w[0] for w in weights]),
                "rep std 2": ar.std_across([w[1] for w in weights]),
                "rep std 3": ar.std_across([w[2] for w in weights])
            }
            
            outputs.append(output)
            mses = [[] for _ in range(reps)]
            _print_train_std(output)

    return pd.DataFrame(outputs)


def _print_train(outputs, color=True):
    """
    Format and print info for training
    :param outputs: dict of values to print
    :param color: bool indicating if we will color and format text
    :return: 
    """
    # maximum std that gives the upper bound of coloring.
    color_max_std = 0.2
    outputs = outputs.copy()
    
    values = outputs.copy()
    keys = {k: k + "=" for k in outputs.keys()}
    values["time"] = st.seconds_to_string(outputs["time"]).rjust(16, ' ')
    
    for k, v in values.items():
        try: v = "{:4d}".format(v)
        except ValueError: 
            try: v = "{:9.6f}".format(v)
            except ValueError: pass
        values[k] = v

    if color:
        keys = {k: de.dim(v) for k, v in keys.items()}
        values["epoch"] = de.bright(values["epoch"])
        values["std"] = de.bright(values["std"])

    message = "\t".join([keys[k] + values[k] for k in values.keys()])

    if color:
        # a number from 0 to 1 where 1 means min error, and 0 means max error
        performance = 1 - min(1, outputs["std"] / color_max_std)
        # color from dark red to 
        message = de.color_back(message, ma.lerp(de.red_hue, de.green_hue, performance), performance, performance)
    
    print(message)
    

def _print_train_std(outputs, color=True):
    """
    Format and print info for training
    :param outputs: dict of values to print
    :param color: bool indicating if we will color and format text
    :return: 
    """
    # maximum std that gives the upper bound of coloring.
    color_max_std = 0.2
    outputs = outputs.copy()

    values = outputs.copy()
    keys = {k: k + "=" for k in outputs.keys()}
    values["time"] = st.seconds_to_string(outputs["time"]).rjust(16, ' ')

    for k, v in values.items():
        try: v = "{:4d}".format(v)
        except ValueError:
            try: v = "{:9.6f}".format(v)
            except ValueError: pass
        values[k] = v

    if color:
        keys = {k: de.dim(v) for k, v in keys.items()}
        values["epoch"] = de.bright(values["epoch"])
        values["cost std"] = de.bright(values["cost std"])

    messages = {k: keys[k] + values[k] for k in values.keys()}

    if color:
        for k in messages.keys():
            if isinstance(outputs[k], int): continue
            # a number from 0 to 1 where 1 means min error, and 0 means max error
            try: performance = 1 - min(1, outputs[k] / color_max_std)
            except TypeError: continue
            # color from red to green
            messages[k] = de.color_back(messages[k], ma.lerp(de.red_hue, de.green_hue, performance), performance, performance)

    print("\t".join([messages[k] for k in sorted(messages.keys())]))
