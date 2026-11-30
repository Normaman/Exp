"""Frequency-order interaction study inspired by FourierMamba (ICML 2025).

This is an AdaIR adaptation/probe, not a reproduction of the paper's Mamba
architecture. It uses a bidirectional GRU over an ordered Fourier spectrum so
the frequency-order hypothesis can be tested without a custom CUDA dependency.
"""
