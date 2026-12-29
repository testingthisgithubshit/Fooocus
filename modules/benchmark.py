"""Revive: benchmark / "Will it run?" helpers.

Runs short test renders for installed checkpoints through Fooocus' own pipeline, records
speed and memory, rates each model for this machine and stores results in a JSON file.
"""
import json
import os
import platform
import threading
import time

import psutil

import modules.config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(ROOT, 'benchmark_results.json')

_cancel = threading.Event()
_running = threading.Lock()


def request_cancel():
    _cancel.set()


def hardware_info() -> dict:
    vm = psutil.virtual_memory()
    info = {
        'cpu': platform.processor() or platform.machine(),
        'cpu_threads': os.cpu_count(),
        'ram_total_gb': round(vm.total / 1024 ** 3, 1),
        'gpu_name': None,
        'vram_total_gb': None,
        'device': 'cpu',
    }
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info['gpu_name'] = props.name
            info['vram_total_gb'] = round(props.total_memory / 1024 ** 3, 1)
            info['device'] = 'cuda'
    except Exception:
        pass
    return info


def _model_path(name):
    from modules.util import get_file_from_folder_list
    p = get_file_from_folder_list(name, modules.config.paths_checkpoints)
    return p if p and os.path.isfile(p) else None


def estimate_fit(name: str, hw: dict = None) -> str:
    """Static estimate from file size / type, for models that are not benchmarked."""
    hw = hw or hardware_info()
    p = _model_path(name)
    if p is None:
        return 'not downloaded'
    size_gb = os.path.getsize(p) / 1024 ** 3
    try:
        from modules.model_type import detect_model_type
        mtype = detect_model_type(p)
    except Exception:
        mtype = ''
    if 'Flux' in mtype:
        return 'unsupported (Flux, phase 2)'
    if hw['device'] != 'cuda':
        return 'CPU only: works but very slow'
    vram = hw['vram_total_gb'] or 0
    # SDXL fp16 weights are ~6.5 GB; Fooocus streams layers, so smaller cards still run it.
    if size_gb <= 3.5:  # fp8 / compact files
        need_ok, need_slow = 4.0, 3.0
    else:
        need_ok, need_slow = 6.0, 4.0
    if vram >= need_ok:
        return 'estimated: good'
    if vram >= need_slow:
        return 'estimated: slow (low VRAM offloading)'
    return 'estimated: very slow / may fail'


def rate(seconds_per_it, peak_vram_gb, hw) -> str:
    if seconds_per_it is None:
        return 'failed'
    if hw['device'] == 'cuda':
        if seconds_per_it <= 2.0:
            return 'green'
        if seconds_per_it <= 6.0:
            return 'yellow'
        return 'red'
    if seconds_per_it <= 20:
        return 'yellow'
    return 'red'


def load_results() -> dict:
    try:
        with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def save_results(data: dict):
    tmp = RESULTS_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, RESULTS_PATH)


def _sync():
    """Wait for queued GPU work so timings measure finished work (no-op on CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class _StepTimer:
    def __init__(self):
        self.times = []
        self.last = None

    def __call__(self, step, x0, x, total_steps, preview=None):
        # Fooocus calls preview callbacks with 5 arguments (step, x0, x, total_steps, preview).
        _sync()
        now = time.perf_counter()
        if self.last is not None:
            self.times.append(now - self.last)
        self.last = now
        if _cancel.is_set():
            import ldm_patched.modules.model_management as mm
            mm.interrupt_current_processing()


def _reset_peak_stats(hw):
    """Reset per-model peak memory counters (allocated and reserved)."""
    if hw['device'] != 'cuda':
        return
    import torch
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        try:
            torch.cuda.reset_max_memory_allocated()
            torch.cuda.reset_max_memory_reserved()
        except Exception:
            pass


def _peak_stats(hw, res):
    if hw['device'] != 'cuda':
        return
    import torch
    try:
        res['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    except Exception:
        pass
    try:
        res['peak_vram_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)
    except Exception:
        pass


def benchmark_model(name: str, size: int = 768, steps: int = 6, seed: int = 1234, warmup: bool = True) -> dict:
    hw = hardware_info()
    res = {'model': name, 'size': size, 'steps': steps, 'seconds_per_it': None, 'total_seconds': None,
           'load_seconds': None, 'peak_vram_gb': None, 'peak_vram_reserved_gb': None, 'peak_ram_gb': None,
           'vae_decode_seconds': None, 'warmup_seconds': None, 'warmup': bool(warmup), 'status': 'ok',
           'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    if _model_path(name) is None:
        res['status'] = 'not downloaded'
        return res
    ram_peak = [psutil.Process().memory_info().rss]
    stop_monitor = threading.Event()

    def monitor():
        while not stop_monitor.is_set():
            ram_peak[0] = max(ram_peak[0], psutil.Process().memory_info().rss)
            time.sleep(0.2)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    try:
        import torch
        import modules.default_pipeline as pipeline
        import modules.core as core
        import modules.patch as _rv_patch
        _rv_patch.ensure_patch_settings()  # sampling outside the async worker needs per-PID settings

        _reset_peak_stats(hw)
        t0 = time.perf_counter()
        pipeline.refresh_everything(refiner_model_name='None', base_model_name=name, loras=[])
        pipeline.assert_model_integrity()
        _sync()
        res['load_seconds'] = round(time.perf_counter() - t0, 2)
        if _cancel.is_set():
            res['status'] = 'cancelled'
            return res
        positive = pipeline.clip_encode(['a photo of a lighthouse on a cliff at sunset'])
        negative = pipeline.clip_encode([''])

        # Time the VAE decode separately by wrapping core.decode_vae for this run only.
        decode_times = []
        orig_decode = core.decode_vae

        def _timed_decode(*a, **k):
            _sync()
            td = time.perf_counter()
            try:
                return orig_decode(*a, **k)
            finally:
                _sync()
                decode_times.append(time.perf_counter() - td)

        def _render(w, h, n, callback):
            core.decode_vae = _timed_decode
            try:
                return pipeline.process_diffusion(
                    positive_cond=positive, negative_cond=negative, steps=n, switch=n,
                    width=w, height=h, image_seed=seed, callback=callback,
                    sampler_name='dpmpp_2m_sde_gpu', scheduler_name='karras', cfg_scale=5.0,
                    disable_preview=True)
            finally:
                core.decode_vae = orig_decode

        if warmup:
            # One step at a small size so first-run kernel compilation / tuning (e.g. MIOpen on
            # AMD ROCm) is not counted. Not included in any timing; peak stats are reset after it.
            tw = time.perf_counter()
            _render(512, 512, 1, None)
            res['warmup_seconds'] = round(time.perf_counter() - tw, 2)
            decode_times.clear()
            if _cancel.is_set():
                res['status'] = 'cancelled'
                return res

        _reset_peak_stats(hw)
        timer = _StepTimer()
        _sync()
        t1 = time.perf_counter()
        imgs = _render(size, size, steps, timer)
        _sync()
        total = time.perf_counter() - t1
        res['total_seconds'] = round(total, 2)
        decode_s = sum(decode_times)
        res['vae_decode_seconds'] = round(decode_s, 2) if decode_times else None
        if timer.times:
            # Intervals between step callbacks: sampling only, VAE decode happens after the last step.
            res['seconds_per_it'] = round(sum(timer.times) / len(timer.times), 3)
        else:
            res['seconds_per_it'] = round(max(total - decode_s, 0) / max(steps, 1), 3)
        _peak_stats(hw, res)
        if _cancel.is_set():
            res['status'] = 'cancelled'
    except Exception as e:
        import traceback
        msg = str(e)
        if _cancel.is_set() or 'interrupt' in msg.lower():
            res['status'] = 'cancelled'
        else:
            print('[Benchmark] failed for', name)
            traceback.print_exc()
            res['status'] = 'failed: ' + (msg[:160] or e.__class__.__name__)
    finally:
        stop_monitor.set()
        ram_peak[0] = max(ram_peak[0], psutil.Process().memory_info().rss)
        res['peak_ram_gb'] = round(ram_peak[0] / 1024 ** 3, 2)
    return res


def _safe_table(hw=None):
    try:
        return build_table(hw)
    except Exception:
        import traceback
        print('[Benchmark] could not build results table')
        traceback.print_exc()
        return []


def run_benchmarks(models, size=768, steps=6, progress=None, warmup=True):
    """Generator yielding (table_rows, status_text).

    Gradio 3.41.2's queue calls the app through an httpx client with a 5 second timeout.
    A generator that blocks longer than that before yielding makes the UI show a bare
    "Error" with no traceback. Yield immediately, then keep yielding about once a second
    while a model is loading or sampling.
    """
    import traceback
    if not _running.acquire(blocking=False):
        yield None, 'A benchmark is already running.'
        return
    try:
        _cancel.clear()
        hw = hardware_info()
        data = load_results()
        data['hardware'] = hw
        data.setdefault('results', {})
        models = [m for m in models if m and m != 'None']
        yield _safe_table(hw), 'Starting benchmark...'
        for i, name in enumerate(models):
            if _cancel.is_set():
                break
            if progress:
                progress(i / max(len(models), 1), f'Benchmarking {name} ...')
            holder = {}

            def _job(model_name=name):
                try:
                    holder['r'] = benchmark_model(model_name, size=int(size), steps=int(steps), warmup=bool(warmup))
                except Exception as e:
                    print('[Benchmark] unexpected error for', model_name)
                    traceback.print_exc()
                    holder['r'] = {
                        'model': model_name, 'status': 'failed: ' + (str(e)[:160] or e.__class__.__name__),
                        'seconds_per_it': None, 'total_seconds': None, 'load_seconds': None,
                        'peak_vram_gb': None, 'peak_ram_gb': None,
                    }

            t0 = time.perf_counter()
            th = threading.Thread(target=_job, daemon=True)
            th.start()
            while th.is_alive():
                th.join(1.0)
                if th.is_alive():
                    elapsed = time.perf_counter() - t0
                    yield _safe_table(hw), f'{i + 1}/{len(models)}: benchmarking {name} ... {elapsed:.0f}s'
            r = holder.get('r') or {'model': name, 'status': 'failed: no result', 'seconds_per_it': None,
                                    'total_seconds': None, 'load_seconds': None, 'peak_vram_gb': None,
                                    'peak_ram_gb': None}
            r['rating'] = rate(r.get('seconds_per_it'), r.get('peak_vram_gb'), hw) if r.get('status') == 'ok' else r.get('status', 'failed')
            data['results'][name] = r
            try:
                save_results(data)
            except Exception:
                print('[Benchmark] could not save results')
                traceback.print_exc()
            yield _safe_table(hw), f'{i + 1}/{len(models)}: {name} -> {r["rating"]}'
        status = 'Cancelled.' if _cancel.is_set() else 'Benchmark finished.'
        yield _safe_table(hw), status
    except Exception as e:
        print('[Benchmark] handler failed')
        traceback.print_exc()
        yield _safe_table(), 'Benchmark failed: ' + (str(e)[:300] or e.__class__.__name__)
    finally:
        _running.release()


RATING_ICON = {'green': '🟢 green', 'yellow': '🟡 yellow', 'red': '🔴 red'}

TABLE_HEADERS = ['Model', 'Status / rating', 's/it', 'Total s', 'VAE decode s', 'Load s', 'Warm-up s',
                 'Peak VRAM GB', 'Peak VRAM reserved GB', 'Peak RAM GB', 'Estimated fit', 'Size GB']


def build_table(hw=None):
    hw = hw or hardware_info()
    data = load_results()
    results = data.get('results', {})
    rows = []
    names = list(modules.config.model_filenames)
    for name in names:
        p = _model_path(name)
        size = round(os.path.getsize(p) / 1024 ** 3, 2) if p else None
        r = results.get(name)
        if p is None and r is None:
            continue
        if r:
            rating = r.get('rating', '')
            rows.append([name, RATING_ICON.get(rating, rating), r.get('seconds_per_it'), r.get('total_seconds'),
                         r.get('vae_decode_seconds'), r.get('load_seconds'), r.get('warmup_seconds'),
                         r.get('peak_vram_gb'), r.get('peak_vram_reserved_gb'), r.get('peak_ram_gb'),
                         estimate_fit(name, hw), size])
        else:
            rows.append([name, 'not benchmarked', None, None, None, None, None, None, None, None,
                         estimate_fit(name, hw), size])
    return rows


def hardware_text() -> str:
    hw = hardware_info()
    gpu = f"{hw['gpu_name']} ({hw['vram_total_gb']} GB VRAM)" if hw['gpu_name'] else 'no GPU detected (CPU mode)'
    return f"**This machine:** {hw['cpu_threads']} CPU threads, {hw['ram_total_gb']} GB RAM, GPU: {gpu}"
