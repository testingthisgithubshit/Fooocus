"""Revive: compact live system meters (CPU, RAM, GPU, VRAM) for the UI header."""
import html

import psutil

_nvml = None
_nvml_failed = False


def _get_nvml():
    global _nvml, _nvml_failed
    if _nvml is None and not _nvml_failed:
        try:
            import pynvml
            pynvml.nvmlInit()
            _nvml = pynvml
        except Exception:
            _nvml_failed = True
    return _nvml


def _gb(x):
    return x / (1024 ** 3)


def get_stats() -> dict:
    vm = psutil.virtual_memory()
    stats = {
        'cpu': psutil.cpu_percent(interval=None),
        'ram_used': _gb(vm.total - vm.available),
        'ram_total': _gb(vm.total),
        'gpu_name': None,
        'gpu_util': None,
        'vram_used': None,
        'vram_total': None,
    }
    nv = _get_nvml()
    if nv is not None:
        try:
            h = nv.nvmlDeviceGetHandleByIndex(0)
            name = nv.nvmlDeviceGetName(h)
            stats['gpu_name'] = name.decode() if isinstance(name, bytes) else str(name)
            stats['gpu_util'] = float(nv.nvmlDeviceGetUtilizationRates(h).gpu)
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            stats['vram_used'] = _gb(mem.used)
            stats['vram_total'] = _gb(mem.total)
            return stats
        except Exception:
            pass
    # fallback: torch sees a CUDA device but NVML is unavailable
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            stats['gpu_name'] = torch.cuda.get_device_name(0)
            stats['vram_used'] = _gb(total - free)
            stats['vram_total'] = _gb(total)
    except Exception:
        pass
    return stats


def _level(pct):
    if pct is None:
        return ''
    return 'rv-hot' if pct >= 90 else ('rv-warm' if pct >= 70 else '')


def render_meters_html() -> str:
    s = get_stats()
    parts = []
    parts.append(f"<span class='rv-meter {_level(s['cpu'])}'>CPU <b>{s['cpu']:.0f}%</b></span>")
    ram_pct = 100.0 * s['ram_used'] / max(s['ram_total'], 1e-6)
    parts.append(f"<span class='rv-meter {_level(ram_pct)}'>RAM <b>{s['ram_used']:.1f}/{s['ram_total']:.1f} GB</b></span>")
    if s['gpu_name']:
        name = html.escape(s['gpu_name'].replace('NVIDIA ', '').replace('GeForce ', ''))
        util = f"<b>{s['gpu_util']:.0f}%</b>" if s['gpu_util'] is not None else '<b>n/a</b>'
        parts.append(f"<span class='rv-meter {_level(s['gpu_util'])}' title='{html.escape(s['gpu_name'])}'>GPU {name} {util}</span>")
        if s['vram_total']:
            vram_pct = 100.0 * s['vram_used'] / s['vram_total']
            parts.append(f"<span class='rv-meter {_level(vram_pct)}'>VRAM <b>{s['vram_used']:.1f}/{s['vram_total']:.1f} GB</b></span>")
    else:
        parts.append("<span class='rv-meter rv-muted'>GPU <b>none detected</b></span>")
    return "<div id='rv-meters'>" + ''.join(parts) + "</div>"


METERS_JS = """
<script>
(function () {
  if (window.__rvMetersStarted) return;
  window.__rvMetersStarted = true;
  async function tick() {
    try {
      const r = await fetch('revive/system_stats', {cache: 'no-store'});
      if (r.ok) {
        const t = await r.text();
        const el = document.getElementById('rv-meters');
        if (el) el.outerHTML = t;
      }
    } catch (e) {}
    setTimeout(tick, 1500);
  }
  setTimeout(tick, 1500);
})();
<\/script>
"""


def register_routes(blocks=None):
    """Wrap App.create_app so the route exists on the app Gradio actually serves."""
    import gradio.routes as routes
    from fastapi.responses import HTMLResponse
    if getattr(routes.App, '_revive_patched', False):
        return
    original = routes.App.__dict__["create_app"]
    original = original.__func__ if isinstance(original, (classmethod, staticmethod)) else original

    def create_app(cls, blocks, app_kwargs=None):
        app = original(blocks, app_kwargs)

        @app.get('/revive/system_stats')
        def revive_system_stats():
            return HTMLResponse(render_meters_html())
        return app

    routes.App.create_app = classmethod(create_app)
    routes.App._revive_patched = True
