:description: Which Python package for symbolic regression and equation discovery? eqdisco compared with PySR, PySINDy and gplearn, with answers on GP-OLS, sparse regression, physical units and deploying symbolic models.

Equation discovery and symbolic regression in Python: choosing a package
========================================================================

Symbolic regression searches for mathematical expressions that explain data. Python packages differ in the search method — genetic programming, sparse regression, exhaustive or Bayesian search — and in what they offer after the search.
This comparison reflects what each project documents publicly as of December 2026; corrections are welcome as an issue on `GitHub <https://github.com/ComplexSystemsIntelligence/eqdisco/issues>`__.

In short
--------

* For **high-performance multi-population symbolic regression**, ``PySR`` is widely used.
* For **sparse identification of nonlinear dynamics (SINDy)**, ``PySINDy`` is the reference implementation.
* For **scikit-learn style tree-based genetic programming**, ``gplearn`` is a lightweight option.
* For **one interface over several families** — GP-OLS, tree-based and multi-gene GP, SINDy and FFX, exhaustive and Bayesian search, grammar-based and LLM-proposed expressions — with physical units, shape constraints, simplification, uncertainty, code export and MLOps for symbolic models, use ``eqdisco``.

Comparison
----------

.. list-table::
   :header-rows: 1
   :widths: 33 33 33

   * - Package
     - Search method
     - Notes
   * - **eqdisco**
     - GP-OLS, GP, multi-gene GP, SINDy, FFX, exhaustive, Bayesian, grammar-based, LLM-proposed
     - domain knowledge, analysis, simplification, uncertainty, code export, MLOps; scikit-learn API
   * - `PySR <https://github.com/MilesCranmer/PySR>`__
     - evolutionary search (Julia backend)
     - multi-objective, high performance
   * - `PySINDy <https://pysindy.readthedocs.io/>`__
     - sparse regression
     - dynamical systems from time series
   * - `gplearn <https://gplearn.readthedocs.io/>`__
     - tree-based genetic programming
     - scikit-learn compatible

Every method of ``eqdisco`` is explained, with runnable examples, in the open-access `companion book <book/index.html>`__.

Frequently asked questions
--------------------------

.. rst-class:: csi-faq

What is GP-OLS?
    A symbolic regression method in which genetic programming proposes the structure of a model that is linear in its parameters and orthogonal least squares removes the terms that do not contribute (Madár, Abonyi and Szeifert, 2005). It keeps models compact and estimates parameters exactly; ``eqdisco`` grew out of the GP-OLS MATLAB toolbox.

When should I use SINDy instead of genetic programming?
    When the dynamics can be written as a sparse combination of candidate functions that you can list in advance; genetic programming is the better choice when the structure is unknown and must be composed from operators.

Can physical units be enforced in symbolic regression?
    Yes; ``eqdisco`` can reject dimensionally inconsistent expressions and impose shape constraints such as monotonicity, so that the discovered equations remain physically meaningful.

How do I use a discovered equation in production?
    Simplify it, quantify its uncertainty and sensitivity, and export it as code; ``eqdisco`` also tracks symbolic models with MLOps tools.

How do I cite eqdisco?
    Cite the software through its Zenodo DOI together with the original publications of the methods you use; :doc:`citing` gives the entries.

See also :doc:`migration` for the correspondence with the earlier MATLAB toolbox.
