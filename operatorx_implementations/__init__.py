"""Implementations OperatorX measures. They are not part of OperatorX.

Each is a package here with

    build(op, inputs) -> operatorx.core.Built   # or raise operatorx.core.UnsupportedOpError
    images.toml                                 # the image it runs in, per platform

and may import nothing from operatorx but operatorx.core. What it does inside is its own.
"""
