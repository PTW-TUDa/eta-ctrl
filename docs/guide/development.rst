.. _development:

Installation and Guide for Developers
=================================================================================

This section describes how to install *ETA Ctrl* using *poetry*, and how to contribute to development.

Contributing to development
-----------------------------

If you would like to contribute, please create an issue in the repository to discuss your suggestions.
Once the general idea has been agreed upon, you can create a merge request from the issue and
implement your changes there.

If you are planning to develop on this package, based on the requirements of another
package, you might want to import directly from a local git repository. To do this,
uninstall ETA Ctrl from the other projects virtual environment and add the path to the local
*ETA Ctrl* repository to the other projects main file:

.. code-block::

    sys.path.append("<path to local ETA Ctrl repository>")


.. _install_poetry:

Installing Poetry
--------------------
This project is being managed by `Poetry  <https://python-poetry.org/docs/#installation>`_.
It's a tool for Python dependency management and packaging.
In order to install the development environment, you need to install Poetry first.

Open a terminal for the next steps (such as PowerShell)

 .. note::
    Depending on where the relevant folders for the installation are located on your OS,
    the terminal may need to be executed as administrator / root.

It's recommended to install Poetry with pipx. This will install Poetry in an isolated environment.
If you don't have pipx installed, you can install it with pip:

.. code-block:: console

    $ python -m pip install pipx
    $ python -m pipx ensurepath

Then install Poetry with pipx:

.. code-block:: console

    $ pipx install poetry==2.5.2


.. note::
    Poetry will initially use the Python version that it has been installed with.
    To change the Python version, see :ref:`managinv_environments_poetry`.

By default, Poetry will create its own virtual environment for each project.
Only if there is already a virtual environment called ".venv" in the project folder, Poetry will use it.
The virtual environments will be installed in:

.. code-block:: none

    C:\Users\<username>\AppData\Local\pypoetry\Cache\virtualenvs\

For more information, see the `Poetry documentation <https://python-poetry.org/docs/#installing-with-pipx>`_.


Installation of ETA Ctrl
-------------------------------------
First, clone the repository to a directory of your choosing. You can use a git GUI for this or
execute the following command. See also :ref:`install_git`.

.. code-block:: console

    $ git clone https://git.ptw.maschinenbau.tu-darmstadt.de/eta-fabrik/public/eta-ctrl

You might be asked for your git login credentials.

.. figure:: figures/10_GitLogin.png
    :width: 300
    :alt: git login

    Git login window.

After this, navigate to the root directory **eta-ctrl**

.. code-block:: console

   $ cd eta-ctrl

\.. and install the project via poetry with the
extra *develop* . This includes all requirements plus everything required for development
and continuous integration checks:

.. code-block:: console

   $ poetry install

.. note::
    Updating the project dependencies is done with the same command.


We use pre-commit to check code before committing. Therefore, after the installation completes,
please install pre-commit before performing the first commits to the repository.
This ensures that your commits will be checked and formatted automatically.

.. code-block:: console

    $ poetry run pre-commit install

.. figure:: figures/11_PreCommit.png
    :width: 600
    :alt: pre-commit installed successfully

    Confirmation of correct pre-commit installation.

.. note::

    When using pre-commit for the first time, it will take longer as it will install all the hooks.

| When using an IDE or code editor, make sure that it uses the virtual environment managed by Poetry.
| For PyCharm, see: https://www.jetbrains.com/help/pycharm/poetry.html#poetry-env
| For VS Code, see: https://code.visualstudio.com/docs/python/environments

.. _managinv_environments_poetry:

Managing Environments with Poetry
-----------------------------------

You can run commands in the virtual environment by using the following command:

.. code-block:: console

    $ poetry run <command>


To check which Python version Poetry is using and get the path of that environment,
execute the following command:

.. code-block:: console

    $ poetry env info

You can change the Python version Poetry uses with:

.. code-block:: console

    $ poetry env use <full python path>

To list all available Python versions on Windows, run:

.. code-block:: console

    $ py -0p


For more information, see the `Poetry docs <https://python-poetry.org/docs/managing-environments>`_.


.. _testing_your_code:

Testing your code
-------------------------------
Please always execute the tests before committing changes. You can do this by navigating to the main
folder of the *ETA Ctrl* repository and executing the following command in a terminal.

.. code-block:: console

    $ poetry run pytest

Or if you have the virtual environment already activated:

.. code-block:: console

    $ pytest

The CI pipeline runs tests in parallel with ``pytest-xdist``. To mirror this locally, use:

.. code-block:: console

    $ poetry run pytest -n auto --maxprocesses 4 --dist loadscope

If you are debugging a failing test and want normal single-process execution, omit the
xdist arguments or pass ``-n 0``.


Editing this documentation
-----------------------------

Sphinx is used as a documentation-generator. The relevant files are located in the *docs*
folder of the repository. If you correctly installed *ETA Ctrl* with the develop
extension, sphinx should already be installed.

You can edit the *.rst-files* in the *docs* folder. A simple text editor is sufficient for this.
A helpful start for learning the syntax can be found `here <https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_.

For test purposes, navigate to the *docs* folder and execute the following command:

.. code-block:: console

    $ poetry run make html

This creates a folder named *_build* (inside the *docs* folder) which allows the HTML pages to
be previewed locally. This folder will not be committed to git. Re-execute this command each
time you edit the documentation to see the changes (you may have to refresh the HTML page).

.. tip::

    Instead of manually refreshing, you can use the `Live Server
    <https://marketplace.visualstudio.com/items?itemName=ritwickdey.LiveServer>`_ extension
    for VS Code (``ritwickdey.liveserver``). Open ``docs/_build/html/index.html`` and click
    **Go Live** in the status bar. The browser tab will reload automatically each time you
    rebuild the documentation.

If you have problems using sphinx see :ref:`sphinx_not_found`.

GitLab - CI/CD
--------------------------------------

Your contribution via pull request can only be merged if the steps from the CI/CD are approved.
The stages are:

- *image-build*: find the matching Python 3.11 and 3.12 images and build any missing image
- *setup*: validate project metadata and the committed lockfile
- *check*: verify the check-style
- *test*: check all tests
- *deploy*: verify correct documentation deploy

All the CI/CD instructions are listed in the *.gitlab-ci.yml* file.

GitLab - Docker containers
-----------------------------

The directory *.gitlab/docker* contains the Dockerfile used to build the dependency
images for the CI/CD pipeline. These images are stored in **Packages & Registries >
Container Registry** and are used by the GitLab jobs defined in *.gitlab-ci.yml*.

The image jobs look up a tag of the form ``ci-deps:py3.12-poetry2.5.2-<sha256>``.
The hash covers ``pyproject.toml``, ``poetry.lock``, the Dockerfile, ``build-image.sh``,
the resolved Python base image digest, the builder image digest, the target platform, the
Poetry version, and ``CI_IMAGE_REFRESH``. Identical inputs share an image across branches.
Source and documentation changes outside these inputs reuse the existing tag. The lookup
and handoff are in ``ensure-image.sh``.

A matching registry image skips Kaniko entirely. When a tag is missing, the job
builds it with layers from the ``ci-deps/cache-osscontainertools`` repository. GitLab
serializes the lookup and build for each Python version to avoid duplicate builds.
The lookup publishes the exact tags for the subsequent jobs.

The lookup job pulls the builder from the project's ``ci-builder`` registry repository
by digest. The image bundles the OSS Container Tools Kaniko fork and ``crane``. The
lookup still resolves the Python base digest from Docker Hub.

To update the builder, adjust the pinned source images in
``build-images.gitlab-ci.yml`` and ``builder.Dockerfile``, then run the manual
``publish-ci-builder`` job. Set ``CI_KANIKO_BUILDER_IMAGE`` to the image reference
printed by the job and verify the pipeline.

GitLab's daily cleanup removes eligible registry tags older than 90 days. The
``ci-builder:latest`` tag keeps the active builder available after its versioned tag
expires. Once all branches that still run CI have moved to a new builder digest,
run ``publish-ci-builder`` with ``CI_RETAIN_CURRENT_BUILDER=1`` on the updated
branch to move the retention tag to the new digest. Image jobs use the digest
from CI configuration.

Increment ``CI_IMAGE_REFRESH`` in ``.gitlab-ci.yml`` to refresh the installed OS packages
or Poetry's own dependencies when the other inputs are unchanged.

The image build uses Poetry 2.5.2 and selects the CPU wheel at the PyTorch version in
``poetry.lock``. Poetry resolves the CPU source in the build container and
``poetry sync --no-root`` installs the dependencies in a separate project environment.
The jobs use that environment and install the current
checkout with ``poetry install --only-root``. The checkout retains the committed
``pyproject.toml`` and ``poetry.lock``, including for package builds and publication.

The setup job uses ``poetry check --lock --strict`` to check that the lockfile matches
the declared dependencies. A new resolution can reorder equivalent platform markers.
The image builds check that the dependency set can be installed and import the expected
CPU wheel on both Python versions.

To debug a build locally, build an image under a local tag.

.. code-block:: console

    $ docker build \
        -t eta-ctrl-ci-local:py3.12 \
        -f .gitlab/docker/dockerfile \
        --build-arg="PYTHON_BASE_IMAGE=python:3.12-slim-trixie" \
        .
