import sys
import os

# Ensure root directory is on the path so server.py and models can be found
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from server import app

# Vercel exposes WSGI applications directly via 'app'
