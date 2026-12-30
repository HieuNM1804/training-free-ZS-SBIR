"""Trusted CUDA bootstrap. No project imports before isolation."""
import ctypes as c
import errno
import json
import os
from pathlib import Path
import struct
import sys

lib = c.CDLL(None, use_errno=True)
lib.syscall.restype = c.c_long


def checked(n):
    if n < 0:
        raise OSError(c.get_errno(), os.strerror(c.get_errno()))
    return n


def sandbox(files, scratch):
    if sys.platform != 'linux' or os.uname().machine != 'x86_64':
        raise RuntimeError('Linux x86_64 required')
    abi = checked(lib.syscall(444, 0, 0, 1))
    # ABI 1 covers read, list, execute and write. Handle REFER and TRUNCATE if present.
    mask = (1 << (15 if abi >= 3 else 14 if abi == 2 else 13)) - 1
    rules = checked(lib.syscall(444, struct.pack('Q', mask), 8, 0))
    rights = {}

    def allow(path, bits):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            checked(lib.syscall(445, rules, 1, struct.pack('=Qi', bits, fd), 0))
            rights[str(path)] = bits
        finally:
            os.close(fd)

    for path in ('/usr', '/etc', '/lib', '/lib64', '/opt', '/sys'):
        if os.path.isdir(path):
            allow(path, 13)
    for path in ('/proc/self/maps', '/proc/self/status', '/proc/self/stat', '/proc/self/cgroup',
                 '/proc/cpuinfo', '/proc/meminfo', '/proc/stat', '/proc/self/mountinfo',
                 '/proc/self/auxv', '/proc/self/cmdline', '/proc/version', '/proc/self/limits'):
        if os.path.isfile(path):
            allow(path, 4)
    for path in ('/proc/driver/nvidia', '/dev/nvidia-caps'):
        if os.path.isdir(path):
            allow(path, 12 if path.startswith('/proc') else 14)
    for path in [Path('/dev/null'), Path('/dev/urandom'), Path('/dev/random'), *Path('/dev').glob('nvidia*')]:
        if path.is_char_device():
            allow(path, 6)
    for path in files:
        allow(path, 4 if path.is_file() else 12)
    allow(scratch, mask & ~1)
    checked(lib.prctl(38, 1, 0, 0, 0))
    checked(lib.syscall(446, rules, 0))
    os.close(rules)
    return abi, rights


def deny_ipc():
    sec = c.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(sec.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError('seccomp_init')
    names = 'connect bind listen sendto sendmsg sendmmsg ptrace process_vm_readv process_vm_writev pidfd_getfd io_uring_setup open_by_handle_at'.split()
    for name in names:
        nr = sec.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EACCES, nr, 0):
            raise RuntimeError(name)
    if sec.seccomp_attr_set(ctx, 4, 1):  # SCMP_FLTATR_CTL_TSYNC
        raise RuntimeError('TSYNC unavailable')
    if sec.seccomp_load(ctx):
        raise RuntimeError('seccomp_load')
    sec.seccomp_release(ctx)
    return names


def isolate():
    import torch
    torch.set_num_threads(1)
    torch.cuda.init()
    # No project, checkpoint, gallery, or query before this point.
    cfg = json.loads(sys.stdin.buffer.readline())
    scratch = Path(os.environ['TMPDIR'])
    abi, rights = sandbox([Path.cwd(), Path(cfg['resources']), Path('/kaggle/working/dino1056/models')], scratch)
    denied = deny_ipc()
    evidence = []
    for path in cfg['blocked']:
        try:
            fd = os.open(path, os.O_RDONLY)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
            evidence.append(exc.errno)
        else:
            os.close(fd)
            raise RuntimeError('unexpected read access')
    for path in cfg['allowed']:
        with open(path, 'rb') as f:
            if not f.read(1):
                raise RuntimeError('positive read test failed')
    print(json.dumps(dict(abi=abi, rights=rights, denied=denied, checks=evidence)), flush=True)

if __name__ == '__main__':
    isolate()
    import runpy
    sys.path.insert(0,os.getcwd())
    runpy.run_module('experiments.one_sketch.worker',run_name='__main__')
