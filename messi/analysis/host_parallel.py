"""Internal CPU host aggregation workers. Only trusted local objects are passed over a Connection.

The parent with an initialized GPU backend is never forked. factory(index, initial) is an importable
module-level callable that builds an object with process(offset, chunk) and finish().
The next batch is not accepted until one process_batch finishes. This backend does not run the original
closure sink; the caller must keep it on a separate sequential path.
"""

import argparse
import importlib
import math
from multiprocessing.connection import Connection
from multiprocessing import reduction
import os
import socket
import subprocess
import sys
import tempfile
import threading
import traceback

from messi.analysis._shared_chunks import pack_shared_chunks, unpack_shared_chunks


_MAX_SHARED_GROUP_BYTES = 256 * 1024 * 1024
_MIN_AUTO_SHARED_GROUP_BYTES = 8 * 1024 * 1024


class HostWorkerError(RuntimeError):
    """CPU worker exception, abnormal exit or response timeout."""


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative Python int")
    return value


def _resolve(module, name):
    value = importlib.import_module(module)
    for part in name.split('.'):
        value = getattr(value, part)
    return value


def _factory_reference(factory):
    module = getattr(factory, '__module__', None)
    name = getattr(factory, '__qualname__', None)
    if not callable(factory) or not module or module == '__main__' or not name or '<' in name:
        raise TypeError('factory must be an importable module-level callable')
    if _resolve(module, name) is not factory:
        raise TypeError('factory import identity mismatch')
    return module, name


class HostEvaluationPool:
    """Bounded synchronous host backend that pins each match to worker index % workers.

    initial_by_match and chunks must be picklable trusted CPU objects. The worker count is
    limited to the match count. Only one chunk batch is in flight; the processor's accumulated
    retention is the caller's responsibility. Very large results also need memory for their transfer.
    """

    def __init__(self, worker_count, factory, initial_by_match, *,
                 timeout_s=300.0, transport='pipe'):
        if os.name != 'posix' or not hasattr(os, 'sched_getaffinity'):
            raise NotImplementedError('host workers only support POSIX CPU affinity/pass_fds environments')
        _integer(worker_count, 'worker_count')
        if worker_count == 0 or not isinstance(initial_by_match, dict) or not initial_by_match:
            raise ValueError('a positive worker count and a non-empty dict of match initial values are required')
        for index in initial_by_match:
            _integer(index, 'match index')
        if worker_count > len(initial_by_match):
            raise ValueError('worker count cannot exceed the match count')
        cpus = sorted(os.sched_getaffinity(0))
        if worker_count > len(cpus):
            raise ValueError('worker count cannot exceed the CPUs allowed for the parent')
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('timeout_s must be a finite positive number')
        if transport not in ('pipe', 'shared', 'auto'):
            raise ValueError("transport must be 'pipe', 'shared', or 'auto'")
        if transport in ('shared', 'auto') and not hasattr(os, 'memfd_create'):
            raise NotImplementedError('shared host transport requires Linux memfd')
        module, name = _factory_reference(factory)
        self._workers = []
        self._indices = set(initial_by_match)
        self._offsets = {}
        self._lock = threading.Lock()
        self._closed = False
        self._timeout = float(timeout_s)
        self.worker_count = worker_count
        self.transport = transport
        self.worker_cpus = tuple(cpus[:worker_count])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1')
        try:
            for shard in range(worker_count):
                parent_socket, child_socket = socket.socketpair()
                connection = Connection(parent_socket.detach())
                log = tempfile.TemporaryFile()
                try:
                    child_env = dict(env, MESSI_HOST_WORKER_CPU=str(self.worker_cpus[shard]))
                    # Pin before the package import. Do not rely on preexec_fn/fork state copying.
                    bootstrap = (
                        "import os,runpy,sys; "
                        "os.sched_setaffinity(0,{int(os.environ['MESSI_HOST_WORKER_CPU'])}); "
                        "sys.argv=['messi.analysis.host_parallel','--worker-fd',sys.argv[1]]; "
                        "runpy.run_module('messi.analysis.host_parallel',run_name='__main__')"
                    )
                    process = subprocess.Popen(
                        [sys.executable, '-c', bootstrap, str(child_socket.fileno())],
                        env=child_env, pass_fds=(child_socket.fileno(),),
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    )
                except BaseException:
                    connection.close()
                    log.close()
                    raise
                finally:
                    child_socket.close()
                worker = (process, connection, log)
                self._workers.append(worker)
                connection.send(('initialize', module, name,
                    [(i, payload) for i, payload in initial_by_match.items() if i % worker_count == shard]))
            for worker in self._workers:
                self._receive(worker)
        except BaseException:
            self.close()
            raise

    @property
    def worker_pids(self):
        return tuple(process.pid for process, _, _ in self._workers)

    def _receive(self, worker):
        process, connection, log = worker
        if not connection.poll(self._timeout):
            raise HostWorkerError(f'worker {process.pid} response timeout')
        try:
            status, payload = connection.recv()
        except (EOFError, OSError) as error:
            log.seek(0, 2)
            size = log.tell()
            log.seek(max(0, size - 4096))
            detail = log.read().decode(errors='replace')
            raise HostWorkerError(f'worker {process.pid} connection closed: {detail}') from error
        if status != 'ok':
            raise HostWorkerError(f'worker {process.pid} failed:\n{payload}')
        return payload

    def process_batch(self, entries):
        """[(match_index, offset, host_chunk)] → {index: process return value}."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('cannot submit two chunk batches at once')
        try:
            if self._closed:
                raise RuntimeError('host pool is closed')
            entries = list(entries)
            seen, offsets = set(), dict(self._offsets)
            groups = [[] for _ in self._workers]
            for index, offset, chunk in entries:
                _integer(index, 'match index')
                _integer(offset, 'offset')
                if index not in self._indices or index in seen:
                    raise ValueError('unregistered match or duplicate match within the batch')
                if index in offsets and offset <= offsets[index]:
                    raise ValueError('match chunk offsets must be strictly increasing')
                seen.add(index)
                offsets[index] = offset
                groups[index % self.worker_count].append((index, offset, chunk))
            pending = []
            shared = []
            try:
                for worker, group in zip(self._workers, groups, strict=True):
                    if group:
                        packed = (
                            pack_shared_chunks(
                                group,
                                byte_limit=_MAX_SHARED_GROUP_BYTES,
                                min_bytes=(
                                    _MIN_AUTO_SHARED_GROUP_BYTES
                                    if self.transport == 'auto' else 0
                                ),
                            ) if self.transport != 'pipe' else None
                        )
                        if packed is None:
                            worker[1].send(('process', group))
                        else:
                            fd, mapping, size, rows = packed
                            shared.append((fd, mapping))
                            worker[1].send(('process_shared', size, rows))
                            reduction.send_handle(worker[1], fd, worker[0].pid)
                        pending.append(worker)
                result = {}
                for worker in pending:
                    result.update(self._receive(worker))
                if set(result) != seen:
                    raise HostWorkerError('worker result match coverage mismatch')
                self._offsets = offsets
                return result
            except BaseException:
                self.close()
                raise
            finally:
                for fd, mapping in shared:
                    mapping.close()
                    os.close(fd)
        except BaseException:
            self.close()
            raise
        finally:
            self._lock.release()

    def finish(self):
        """Collect per-match finish results, then shut down all workers."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('cannot finish while a chunk is being processed')
        try:
            if self._closed:
                raise RuntimeError('host pool is closed')
            try:
                for _, connection, _ in self._workers:
                    connection.send(('finish',))
                result = {}
                for worker in self._workers:
                    result.update(self._receive(worker))
                if set(result) != self._indices:
                    raise HostWorkerError('worker finish match coverage mismatch')
                return result
            finally:
                self.close()
        finally:
            self._lock.release()

    def close(self):
        """Shut down only the workers this pool created. Safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        for process, connection, log in self._workers:
            connection.close()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finally:
                log.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _worker(fd):
    if os.environ.get('JAX_PLATFORMS') != 'cpu' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('host workers must not expose a GPU')
    if os.sched_getaffinity(0) != {int(os.environ['MESSI_HOST_WORKER_CPU'])}:
        raise RuntimeError('host worker single-CPU affinity mismatch')
    connection = Connection(fd)
    try:
        command, module, name, initial = connection.recv()
        if command != 'initialize':
            raise ValueError('worker initialization order mismatch')
        factory = _resolve(module, name)
        processors = {index: factory(index, value) for index, value in initial}
        connection.send(('ok', None))
        while True:
            message = connection.recv()
            if message[0] == 'process':
                result = {index: processors[index].process(offset, chunk)
                          for index, offset, chunk in message[1]}
                connection.send(('ok', result))
            elif message[0] == 'process_shared':
                fd = reduction.recv_handle(connection)
                mapping, group = unpack_shared_chunks(fd, message[1], message[2])
                try:
                    result = {index: processors[index].process(offset, chunk)
                              for index, offset, chunk in group}
                finally:
                    del group
                    mapping.close()
                connection.send(('ok', result))
            elif message[0] == 'finish':
                connection.send(('ok', {index: p.finish() for index, p in processors.items()}))
                break
            else:
                raise ValueError('unknown worker command')
    except EOFError:
        pass
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-fd', type=int, required=True)
    _worker(parser.parse_args().worker_fd)
