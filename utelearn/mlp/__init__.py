import os
import sys

_LIBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Libs")
if _LIBS_DIR not in sys.path:
    sys.path.insert(0, _LIBS_DIR)

import loss as loss
import activation as activation
import dense as layer
import optimizer as optimizer
import accuracy as accuracy
import model_batches as model
import plot2D as plot2D
