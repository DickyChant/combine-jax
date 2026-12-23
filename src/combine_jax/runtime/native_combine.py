"""Run native Combine in a directory: native_combine.py DIRECTORY ARGUMENTS... (CMSSW Python 3.9 compatible)."""
import os
import sys

if __name__ == '__main__':
    os.chdir(sys.argv[1])
    os.execvp('combine', ['combine', *sys.argv[2:]])
