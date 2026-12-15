import os
import sys

# The server's modules are imported by name, as main.py imports them.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
