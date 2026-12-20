> A benchmark problem with training and test data and its ground truth. The generating formula in the variable names of feature_names. Units of the variables and of the target (key "__target__"); empty if unknown.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.Problem.html

# eqdisco.datasets.Problem

classeqdisco.datasets.Problem(*name*, *X_train*, *y_train*, *X_test*, *y_test*, *truth*, *feature_names*, *units=<factory>*, *source=''*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/datasets.html#Problem)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A benchmark problem with training and test data and its ground truth.

Attributes:

**name**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**X_train, y_train, X_test, y_test**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**truth**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

The generating formula in the variable names of `feature_names`.

**feature_names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**units**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Units of the variables and of the target (key `"__target__"`); empty if unknown.

**source**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
