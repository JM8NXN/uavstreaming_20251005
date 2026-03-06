import socket

try:
    from absl import flags
    FLAGS = flags.FLAGS
    FLAGS(['train_sc.py'])
except Exception:
    class _FallbackFlags:
        def __call__(self, argv):
            return argv

    FLAGS = _FallbackFlags()


