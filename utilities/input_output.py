#!/usr/bin/env python3
import sys
import time
import subprocess
import shutil
from traceback import format_exc
import configurations as config
from utilities import string_utils as st
from utilities.get_key import getch

"""
This script is for IO related functions that are not specifically reading or writing files. 
It is not meant to be run on its own, but rather support other scripts.
"""


def input_number(prompt):
    """
    Prompt for input that has to be a number
    :param prompt: 
    :return: 
    """
    while True:
        try: return st.parse_number(input(prompt))
        except (ValueError, TypeError): pass


def confirm(prompt):
    """
    Prompt for y/n input for confirmation.
    :param prompt: string message to use as prompt
    :return: True if y is pressed, False otherwise
    """
    while True:
        print(prompt, end='', flush=True)
        inp = getch().lower()
        if inp in ['y', 'n']:
            print(inp)
            return inp == 'y'
        print()


def process(command, timeout=None, max_tries=10):
    """
    Run a subprocess and wait for it to end.
    :param command: unix
    :param timeout: possibility of setting a timeout to use before restarting process
    :param max_tries: number of times to restart the process before throwing an exception
    :return: (stdout, stderr) of process
    """
    for i_try in range(max_tries):
        time_begin = time.time()
        if config.verbose: print("# running process:", command)
        proc = subprocess.Popen(command, shell=True)
        # wait for subprocess to end
        try: 
          results = proc.communicate(timeout=timeout)
          timing = time.time() - time_begin
          if config.verbose: print("# Process succeeded in %.2f seconds" % timing)
          return results  
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            timing = time.time() - time_begin
            print("Subprocess attempt %d timed out after %.1f seconds" % (i_try, timing))
    print("Max number of tries (%d) for subprocess exceeded." % max_tries)
    raise subprocess.TimeoutExpired(command, timeout)


def print_overwrite(*line, sep=" "):
    """
    Print by overwriting the last print line. No newline is included here.
    :param line: string line to print
    :param sep: string separating each element in param line
    :return: 
    """
    sys.stdout.write("\r" + st.join(line, sep))
    sys.stdout.flush()


def print_traceback():
    print(format_exc())


def get_terminal_width():
    """
    Get the number of characters that makes up the width of the terminal.
    Defaults to 80.
    :return: int terminal width
    """
    return shutil.get_terminal_size((80, 20))[0]

