.. _python_install:

Set up Python and Git
======================

This section explains how to set up Python and Git.
If you have already set this up, you can go to the :ref:`install` or :ref:`development` sections.

Installation of Python
------------------------

If you do not already have it, install Python (64 Bit) on your device. ETA Ctrl supports Python versions between
**3.11** and **3.12**.

For a new installation, use the latest Python 3.12 security release. Python 3.11 and 3.12
security releases are published as source archives on python.org. On Windows, use a distributor
that supplies current 64-bit builds, such as `uv-managed Python
<https://docs.astral.sh/uv/guides/install-python/>`_.

.. code-block:: console

    $ uv python install 3.12
    $ uv python find 3.12

Use the reported interpreter path when :ref:`selecting the Python environment in uv <managing_uv_environments>`.

The screenshots below illustrate the traditional Windows installer for Python 3.11.x from
`python.org <https://www.python.org/downloads/windows/>`_.

.. figure:: figures/1_DownloadFiles.png
   :scale: 80 %
   :alt: Picture of possible download files from python.org.

   Selection of download files from python.org.

When installing, select the "Add Python to PATH" option and also make sure that "pip" is installed.
In addition to this, it typically makes sense to "Add Python to environment variables" which allows
other programs to find it. The setup process and selected options are shown in the following
figures.

.. |bild1| image:: figures/2_Install.png
   :width: 330
   :alt: install
.. |bild2| image:: figures/3_Pip.png
   :width: 330
   :alt: pip
.. |bild3| image:: figures/4_PATH.png
   :width: 330
   :alt: PATH
.. |bild4| image:: figures/5_Finish.png
   :width: 330
   :alt: finish


|bild1| |bild2|
|bild3| |bild4|


.. note::
    Using **Anaconda** is not supported and can lead to weird errors. Especially Anaconda should
    not be combined with a version of CPython on the same machine.

.. _install_git:

Installation of Git
----------------------------------------------

If you do not already have it, install Git on your device. For Windows, you can download
it from `git-scm.com <https://git-scm.com/download/win>`_. Alternatively, it is also
possible to use GUIs (Graphical User Interfaces) for git such as SourceTree or `GitHub Desktop <https://github.com/apps/desktop>`_. If you have problems with git, see the :ref:`faq`.
