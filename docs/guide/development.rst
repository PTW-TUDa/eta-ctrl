.. _development:

Installation and Guide for Developers
=================================================================================

This section describes how to set up *ETA Ctrl* with *uv* and contribute to development.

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


.. _install_uv:

Installing uv
-------------

Install uv using the `uv installation guide <https://docs.astral.sh/uv/getting-started/installation/>`_.
CI uses uv 0.13.10. Check your version with ``uv --version``. See
:ref:`managing_uv_environments` to select a supported Python interpreter.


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

Install the project from the lockfile. The default development group includes
the tools for CI checks, the documentation dependencies, and the examples:

.. code-block:: console

   $ uv sync

.. note::
    Run ``uv sync`` after pulling an updated lockfile.
    See :ref:`refresh_dependencies` to update the lockfile itself.


We use pre-commit to check code before committing. Therefore, after the installation completes,
please install pre-commit before performing the first commits to the repository.
This ensures that your commits will be checked and formatted automatically.

.. code-block:: console

    $ uv run pre-commit install

.. figure:: figures/11_PreCommit.png
    :width: 600
    :alt: pre-commit installed successfully

    Confirmation of correct pre-commit installation.

.. note::

    When using pre-commit for the first time, it will take longer as it will install all the hooks.

Select the Python interpreter in the project's ``.venv`` directory when
configuring your IDE. See the `VS Code Python environments guide
<https://code.visualstudio.com/docs/python/environments>`_.

.. _managing_uv_environments:

Managing environments with uv
-----------------------------

uv creates a ``.venv`` in the checkout. Run commands in that environment
with ``uv run``. To list interpreters or select a different supported
Python version, run:

.. code-block:: console

    $ uv python list --only-installed
    $ uv sync --python 3.12
    $ uv run python --version

Pass the full path to a Python executable to ``--python`` to select a particular
installation. Local development and CI use the PyTorch CPU index on all supported
platforms. For a separate user environment with hardware-specific PyTorch, see
:ref:`torch_backend_selection`.


.. _testing_your_code:

Testing your code
-------------------------------
Please always execute the tests before committing changes. You can do this by navigating to the main
folder of the *ETA Ctrl* repository and executing the following command in a terminal.

.. code-block:: console

    $ uv run pytest

Or if you have the virtual environment already activated:

.. code-block:: console

    $ pytest

The CI pipeline runs tests in parallel with ``pytest-xdist``. To mirror this locally, use:

.. code-block:: console

    $ uv run pytest -n auto --maxprocesses 4 --dist loadscope

If you are debugging a failing test and want normal single-process execution, omit the
xdist arguments or pass ``-n 0``.


.. _refresh_dependencies:

Refreshing Python and dependencies
----------------------------------

1. Inspect the release notes and package metadata for new Python versions and dependency releases.
   Check direct and transitive Python constraints, and verify Windows and Linux wheels for the
   native packages in the runtime dependencies and the ``examples`` extra.
2. Adjust the constraints in ``pyproject.toml`` and update the lockfile with
   ``uv lock --upgrade-package <package>``. Use ``uv lock --upgrade`` for a
   complete dependency refresh. Review version changes and Python markers.
3. Repeat the install and tests in a clean environment for each supported Python minor version.
   Include the ``examples`` extra and ``docs`` group so that the checks cover PPO training and model reload,
   Pyomo and CPLEX, FMU simulation, scenario resampling, and documentation.
4. Run the static checks and build the documentation. Record version ceilings and any changes
   to behavior in the merge request.

.. code-block:: console

    $ uv lock --check
    $ uv sync --python <new python version>
    $ uv run pytest -n auto --maxprocesses 4 --dist loadscope -o log_cli=0
    $ uv run pre-commit run --all-files
    $ uv run make -C docs clean ci-html

Editing this documentation
-----------------------------

Sphinx is used as a documentation-generator. The relevant files are located in the *docs*
folder of the repository. The default development environment includes Sphinx
through the ``docs`` dependency group. To build with only that group, run
``uv run --no-default-groups --group docs make -C docs ci-html`` from
the repository root.

You can edit the *.rst-files* in the *docs* folder. A simple text editor is sufficient for this.
A helpful start for learning the syntax can be found `here <https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html>`_.

For test purposes, navigate to the *docs* folder and execute the following command:

.. code-block:: console

    $ uv run make html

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

The image jobs look up a tag of the form ``ci-deps:py3.12-uv-<sha256>``.
The hash covers ``pyproject.toml``, ``uv.lock``, the Dockerfile with its pinned
uv image, ``build-image.sh``,
the resolved Python base image digest, the builder image digest, the target platform, the
``CI_IMAGE_REFRESH``. Identical inputs share an image across branches.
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

Increment ``CI_IMAGE_REFRESH`` in ``.gitlab-ci.yml`` to refresh the installed OS
packages when the other inputs are unchanged.

The image build installs locked dependencies with ``uv sync --locked --no-install-project``
and checks that PyTorch reports a CPU-only build. CI jobs install the current checkout
into that environment. The setup job runs ``uv lock --check``. Release jobs build the
wheel and source distribution with ``uv build --no-sources`` and upload them with
``uv publish``.

To debug a build locally, build an image under a local tag.

.. code-block:: console

    $ docker build \
        -t eta-ctrl-ci-local:py3.12 \
        -f .gitlab/docker/dockerfile \
        --build-arg="PYTHON_BASE_IMAGE=python:3.12-slim-trixie" \
        .
