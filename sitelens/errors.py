"""Errors that are the caller's fault, as against faults of the data, the server or the network."""


class BadInput(ValueError):
    """The request cannot be served as asked: a malformed bbox, too many tiles,
    an area the layer does not cover, an unknown layer name. The API answers 422
    for this class only."""
