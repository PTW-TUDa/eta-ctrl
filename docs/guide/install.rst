.. _install:

Installation for Users
================================================

This guide covers installing ETA Ctrl as a user. For a development checkout using
``uv sync``, see :ref:`development`.

.. _create_virtual_environment:

Creating a virtual environment (recommended)
-----------------------------------------------------

A **virtual environment** is a Python environment which isolates its Python interpreter, libraries,
and scripts installed. It's isolated from other virtual environments, and (by default)
from any libraries installed in the "system" Python (the main Python environment installed on your
operating system). This isolation prevents conflicting libraries or versions from affecting each other.

In order to use a virtual environment, it must first be created in an arbitrary directory
on the computer. Open a terminal (for example cmd or PowerShell on Windows) and execute the
following commands.

.. code-block:: console

    $ python -m venv <Any folder>/.venv

Navigate to your chosen directory, then activate the virtual environment:

.. code-block:: console

    $ .venv/scripts/activate

The creation and activation of the environment are shown in the following figure.

.. figure:: figures/6_ActivateVE.png
   :width: 700
   :alt: Activate virtual environment

   Create and activate virtual environment.

When the virtual environment is activated, *(.venv)* is prefixed to the console line.
The commands in the following chapters can be executed in the virtual environment without
any adjustments.

.. note::

   Some IDEs (Integrated Development Environments) such as PyCharm or code editors like VS Code
   will automate the activation of the virtual environment for you.

Installing with the standard CPU backend
----------------------------------------

With :ref:`uv installed <install_uv>` and a fresh virtual environment active, install
ETA Ctrl from PyPI with the CPU build of PyTorch:

.. code-block:: console

   $ uv pip install --torch-backend=cpu eta-ctrl

.. _torch_backend_selection:

Installation with automatic PyTorch backend selection
-----------------------------------------------------

With :ref:`uv installed <install_uv>` and a fresh virtual environment active, install ETA Ctrl from PyPI.

.. code-block:: console

   $ uv pip install --torch-backend=auto eta-ctrl

Automatic backend selection lets you use a supported GPU for reinforcement learning
without choosing a PyTorch build yourself. uv checks your hardware and drivers
and installs the CPU build if it finds no compatible GPU. See the
`uv PyTorch guide <https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection>`_.

Installation via pip
------------------------------

With plain pip, the available PyTorch build depends on your platform and package index:

.. code-block:: console

   $ pip install eta_ctrl

It's recommended to install the package in a virtual environment. See :ref:`create_virtual_environment`

.. note::

   ETA Ctrl supports Python versions between 3.11 and 3.12 (inclusive).

To install the additional dependencies used by the examples, include the
``examples`` extra.

.. code-block:: console

   $ pip install "eta-ctrl[examples]"
