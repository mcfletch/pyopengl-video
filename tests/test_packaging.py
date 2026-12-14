"""What this distribution declares about itself: its requirement on PyOpenGL and its version.

The version is read from the *installed metadata* rather than from
``pyproject.toml``, because metadata is what a resolver reads. A checkout whose
metadata has gone stale fails here too: it is the same staleness that makes a
locally built wheel disagree with the source it came from.
"""
import importlib.metadata

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

import pyopengl_video

DISTRIBUTION = 'pyopengl-video'


def declared(name):
    """This distribution's declared requirement on *name*, or None"""
    wanted = canonicalize_name(name)
    for raw in importlib.metadata.requires(DISTRIBUTION) or []:
        requirement = Requirement(raw)
        if canonicalize_name(requirement.name) == wanted and not requirement.marker:
            return requirement
    return None


class TestTheDeclaredStack:
    def test_pyopengl_is_required(self):
        assert declared('PyOpenGL') is not None, (
            'the whole package is texture and framebuffer calls; PyOpenGL is '
            'not optional')

    def test_the_floor_is_the_4_0_release(self):
        """PyOpenGL 4.0.0 has the DMA-BUF entry points this package calls and the stub for them."""
        requirement = declared('PyOpenGL')
        assert requirement.specifier.contains('4.0.0'), str(requirement)
        assert not requirement.specifier.contains('4.0.0b3', prereleases=True), (
            f'the floor is lower than 4.0.0: {requirement}')


class TestTheInstalledStack:
    def test_the_installed_pyopengl_satisfies_the_floor(self):
        """A stale environment resolves differently from a fresh one, and this
        is where that shows up rather than in a driver call three files away."""
        requirement = declared('PyOpenGL')
        installed = importlib.metadata.version('PyOpenGL')
        assert requirement.specifier.contains(installed, prereleases=True), (
            f'PyOpenGL {installed} is installed, which does not satisfy '
            f'{requirement}')

    def test_the_metadata_version_matches_the_module(self):
        """They part company when an editable install has not been refreshed
        after a version bump, which is exactly when a release is being cut."""
        assert (Version(importlib.metadata.version(DISTRIBUTION))
                == Version(pyopengl_video.__version__))


def test_the_version_is_a_release_number_a_resolver_can_order():
    version = Version(pyopengl_video.__version__)
    assert version.release, pyopengl_video.__version__


if __name__ == '__main__':  # pragma: no cover - convenience
    raise SystemExit(pytest.main([__file__]))
