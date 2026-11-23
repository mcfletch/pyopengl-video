"""The backend record: what it says it can do, and what discovery narrows that to."""
import json
import os
import subprocess
import sys
import textwrap
import types

import pytest

from pyopengl_video import decoder as decoder_module
from pyopengl_video import decoders, encoders, open_decoder, open_encoder
from pyopengl_video import encoder as encoder_module
from pyopengl_video.backend import (
    ES_REASON,
    Backend,
    available,
    context_is_es,
    describe,
    explanations,
)
from pyopengl_video.decoder import DecoderUnavailable
from pyopengl_video.encoder import EncoderUnavailable


def backend(**changes):
    made = Backend(name='fake', vendor='none', codecs=frozenset({'h264', 'hevc', 'av1'}),
                   max_size=(4096, 4096), zero_copy=True, probe=lambda: True,
                   factory=lambda *arguments, **options: (arguments, options))
    return made.replace(**changes)


class TestSizes:
    def test_a_codec_with_no_limit_of_its_own_takes_the_backends(self):
        assert backend().largest('hevc') == (4096, 4096)

    def test_a_codec_with_its_own_limit_is_held_to_it(self):
        made = backend(max_size=(8192, 4352), sizes={'h264': (4096, 4096)})
        assert made.largest('h264') == (4096, 4096)
        assert made.supports(8192, 4320, 'hevc')
        assert not made.supports(8192, 4320, 'h264')

    def test_a_codec_it_does_not_have_is_not_supported_at_any_size(self):
        assert not backend().supports(16, 16, 'vp9')


class TestWhatTheHardwareOffers:
    def test_a_backend_that_cannot_ask_is_reported_as_registered(self):
        made = backend()
        assert made.on_this_machine() is made

    def test_the_record_is_narrowed_to_the_codecs_the_hardware_has(self):
        found = backend(capabilities=lambda: {'hevc': (8192, 4352),
                                              'h264': (4096, 2304)}).on_this_machine()
        assert found.codecs == frozenset({'hevc', 'h264'})
        assert found.largest('hevc') == (8192, 4352)
        assert found.largest('h264') == (4096, 2304)
        assert found.max_size == (8192, 4352)

    def test_a_codec_the_hardware_has_and_the_backend_does_not_is_left_out(self):
        found = backend(capabilities=lambda: {'vp9': (4096, 4096),
                                              'av1': (4096, 4096)}).on_this_machine()
        assert found.codecs == frozenset({'av1'})

    def test_hardware_with_none_of_its_codecs_is_no_backend(self):
        assert backend(capabilities=dict).on_this_machine() is None
        assert list(available([backend(capabilities=dict)])) == []

    def test_a_backend_that_cannot_answer_is_left_out_and_the_rest_are_found(self):
        def fails():
            raise RuntimeError('the driver went away')

        found = list(available([backend(name='broken', capabilities=fails), backend()]))
        assert [entry.name for entry in found] == ['fake']

    def test_a_backend_that_does_not_probe_is_never_asked_its_codecs(self):
        asked = []
        made = backend(probe=lambda: False, capabilities=lambda: asked.append(1) or {})
        assert list(available([made])) == []
        assert asked == []


class TestDescribing:
    def test_each_backend_is_named_with_its_codecs_and_size(self):
        assert describe([backend(codecs=frozenset({'h264'}))]) == (
            "[('fake', ['h264'], (4096, 4096))]")

    def test_no_backends_is_said_in_a_word(self):
        assert describe([]) == 'none'


class TestOpening:
    @pytest.fixture
    def narrowed(self, monkeypatch):
        made = backend(capabilities=lambda: {'hevc': (1920, 1080)})
        monkeypatch.setattr(encoder_module, 'BACKENDS', [made])
        monkeypatch.setattr(decoder_module, 'BACKENDS', [made])

    @pytest.mark.usefixtures('narrowed')
    def test_discovery_reports_the_codecs_the_hardware_has(self):
        assert [sorted(found.codecs) for found in encoders()] == [['hevc']]
        assert [sorted(found.codecs) for found in decoders()] == [['hevc']]

    @pytest.mark.usefixtures('narrowed')
    def test_a_codec_is_opened_by_any_of_its_names(self):
        arguments, options = open_encoder(1280, 720, codec='h265')
        assert arguments == (1280, 720)
        assert options['codec'] == 'hevc'
        _, options = open_decoder('hvc1')
        assert options['codec'] == 'hevc'

    @pytest.mark.usefixtures('narrowed')
    def test_a_codec_the_hardware_lacks_is_refused_though_the_backend_drives_it(self):
        with pytest.raises(EncoderUnavailable, match="'hevc'"):
            open_encoder(1280, 720, codec='av1')
        with pytest.raises(DecoderUnavailable, match='av1'):
            open_decoder('av1')

    @pytest.mark.usefixtures('narrowed')
    def test_a_size_past_the_codecs_limit_is_refused(self):
        with pytest.raises(EncoderUnavailable, match='3840x2160'):
            open_encoder(3840, 2160, codec='hevc')


class TestAnOpenGLESContext:
    """The conversion pass is GLSL 330 core. Some ES drivers refuse that version.
    radeonsi accepts it in an ES context and crashes in the link."""

    def test_no_backend_is_available(self, monkeypatch):
        monkeypatch.setattr('pyopengl_video.backend.context_is_es', lambda: True)
        assert list(available([backend()])) == []

    def test_the_reason_is_given(self, monkeypatch):
        monkeypatch.setattr('pyopengl_video.backend.context_is_es', lambda: True)
        assert explanations([backend()]) == [ES_REASON]

    def test_the_reason_says_what_each_driver_does(self):
        assert 'radeonsi accepts it and crashes' in ES_REASON
        assert 'refuse' in ES_REASON

    def test_a_desktop_context_is_left_alone(self, monkeypatch):
        monkeypatch.setattr('pyopengl_video.backend.context_is_es', lambda: False)
        made = backend()
        assert list(available([made])) == [made]


def binding(version):
    """A stand-in for an OpenGL binding module whose ``glGetString`` answers `version`."""
    made = types.ModuleType('binding')

    def glGetString(name):
        assert name == 0x1F02
        if isinstance(version, Exception):
            raise version
        return version

    made.glGetString = glGetString
    return made


@pytest.fixture
def loaded(monkeypatch):
    """Replace the OpenGL bindings the process has loaded, and ask no EGL context.

    Returns ``load(**modules)`` naming ``GL``, ``GLES2`` or ``GLES3`` modules;
    any it does not name is absent from ``sys.modules``.
    """
    monkeypatch.setattr('pyopengl_video.backend._egl_context_is_es', lambda: None)

    def load(**modules):
        for name in ('GL', 'GLES2', 'GLES3'):
            if name in modules:
                monkeypatch.setitem(sys.modules, f'OpenGL.{name}', modules[name])
            else:
                monkeypatch.delitem(sys.modules, f'OpenGL.{name}', raising=False)

    return load


class TestReadingTheVersion:
    def test_the_version_string_decides(self, loaded):
        loaded(GL=binding(b'OpenGL ES 3.2 Mesa 25.2'))
        assert context_is_es()
        loaded(GL=binding(b'4.6 (Core Profile) Mesa 25.2'))
        assert not context_is_es()

    def test_an_es_binding_alone_is_asked(self, loaded):
        loaded(GLES2=binding(b'OpenGL ES 3.0 Mesa 25.2'))
        assert context_is_es()

    def test_the_binding_is_found_without_importing_desktop_gl(self, loaded, monkeypatch):
        loaded(GLES3=binding(b'OpenGL ES 3.1 ANGLE'))
        refused = []

        class Refuse:
            def find_spec(self, name, *_):
                if name == 'OpenGL.GL' or name.startswith('OpenGL.GL.'):
                    refused.append(name)
                    raise ImportError(name)

        monkeypatch.setattr(sys, 'meta_path', [Refuse(), *sys.meta_path])
        assert context_is_es()
        assert refused == []

    def test_the_binding_the_context_was_named_for_is_asked(self, loaded, monkeypatch):
        loaded(GL=binding(b'4.6 (Core Profile) Mesa 25.2'),
               GLES2=binding(b'OpenGL ES 3.2 Mesa 25.2'))
        monkeypatch.setattr('OpenGL.dispatch.context_api', lambda *_: 'GLES2')
        assert context_is_es()
        monkeypatch.setattr('OpenGL.dispatch.context_api', lambda *_: 'GL')
        assert not context_is_es()

    def test_no_binding_loaded_is_not_es(self, loaded):
        loaded()
        assert not context_is_es()

    def test_no_context_is_not_es(self, loaded):
        loaded(GL=binding(RuntimeError('no context')))
        assert not context_is_es()

    def test_an_empty_answer_is_not_es(self, loaded):
        loaded(GL=binding(None))
        assert not context_is_es()

    def test_an_egl_context_names_its_api_before_the_version_is_read(self, loaded, monkeypatch):
        loaded(GL=binding(RuntimeError('the version must not be read')))
        monkeypatch.setattr('pyopengl_video.backend._egl_context_is_es', lambda: True)
        assert context_is_es()
        monkeypatch.setattr('pyopengl_video.backend._egl_context_is_es', lambda: False)
        assert not context_is_es()


#: Makes a surfaceless EGL context of the API named in ``argv[1]``, current, then
#: reports what ``context_is_es`` says and what the process has loaded. The
#: finder refuses the desktop tables, as an ES-only host has none.
ASKS_A_REAL_CONTEXT = textwrap.dedent("""
    import json, sys
    import importlib.abc

    SHARED = ('OpenGL.raw.GL', 'OpenGL.raw.GL._types', 'OpenGL.raw.GL._lookupint')

    class NoDesktop(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name in SHARED:
                return None
            if name.startswith(('OpenGL.GL.', 'OpenGL.raw.GL.')) or name in ('OpenGL.GL', 'OpenGL.raw.GL'):
                raise ImportError('no desktop OpenGL here: ' + name)

    sys.meta_path.insert(0, NoDesktop())
    from OpenGL import EGL, GLES3
    from pyopengl_video.backend import context_is_es

    es = sys.argv[1] == 'es'
    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    EGL.eglInitialize(display, EGL.EGLint(), EGL.EGLint())
    EGL.eglBindAPI(EGL.EGL_OPENGL_ES_API if es else EGL.EGL_OPENGL_API)
    config = (EGL.EGLConfig * 1)()
    EGL.eglChooseConfig(
        display,
        (EGL.EGLint * 3)(EGL.EGL_RENDERABLE_TYPE,
                         EGL.EGL_OPENGL_ES3_BIT if es else EGL.EGL_OPENGL_BIT, EGL.EGL_NONE),
        config, 1, EGL.EGLint())
    wanted = [EGL.EGL_CONTEXT_CLIENT_VERSION, 3, EGL.EGL_NONE] if es else [EGL.EGL_NONE]
    context = EGL.eglCreateContext(display, config[0], EGL.EGL_NO_CONTEXT,
                                   (EGL.EGLint * len(wanted))(*wanted))
    if not EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, context):
        sys.exit(77)
    print(json.dumps({'es': context_is_es(),
                      'desktop_loaded': sorted(n for n in sys.modules
                                               if n == 'OpenGL.GL' or n.startswith('OpenGL.GL.'))}))
""")


#: The child's exit status where this machine will not make the context.
NO_CONTEXT = 77


def ask_in_a_context(kind):
    environment = dict(os.environ, PYOPENGL_PLATFORM='egl', EGL_PLATFORM='surfaceless',
                       LIBGL_ALWAYS_SOFTWARE='1')
    environment.pop('DISPLAY', None)
    environment.pop('WAYLAND_DISPLAY', None)
    done = subprocess.run([sys.executable, '-c', ASKS_A_REAL_CONTEXT, kind],
                          capture_output=True, text=True, env=environment, timeout=120,
                          check=False)
    assert done.returncode in (0, NO_CONTEXT), done.stderr[-3000:]
    if done.returncode == NO_CONTEXT:
        pytest.skip(f'no surfaceless EGL {kind} context here')
    return json.loads(done.stdout.strip().splitlines()[-1])


class TestAnEglContext:
    def test_an_es_context_is_es_and_loads_no_desktop_gl(self):
        found = ask_in_a_context('es')
        assert found['es']
        assert found['desktop_loaded'] == []

    def test_a_desktop_context_is_not_es(self):
        assert not ask_in_a_context('gl')['es']
