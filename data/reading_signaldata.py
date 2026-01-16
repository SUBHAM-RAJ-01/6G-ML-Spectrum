#!/usr/bin/env python
# coding: utf-8


import numpy as np

data=np.fromfile('path/filename.data',np.int16)

data_iq = data[0::2] + 1j*data[1::2]

signal_real = np.real(data_5g_iq)
signal_imaginary = np.imag(data_5g_iq)
