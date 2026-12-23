# mlp.py - Unified NumPy Neural Network Framework

import os
import sys
import math
import pickle
import numpy as np

# Thêm thư mục Libs vào sys.path để giữ nguyên toàn bộ code trong Libs/
_LIBS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Libs")
if _LIBS_DIR not in sys.path:
    sys.path.insert(0, _LIBS_DIR)

# Import all core components of the custom framework
from .Libs import loss as loss
from .Libs import activation as activation
from .Libs import dense as layer
from .Libs import optimizer as optimizer
from .Libs import accuracy as accuracy
from .Libs import model_batches as model
from .Libs import plot2D as plot2D
