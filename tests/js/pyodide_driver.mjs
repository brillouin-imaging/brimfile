// Mechanical RPC driver: loads a real pyodide runtime in Node, mounts the
// brimfile source tree into it, wraps a real `ZarrFile` (from
// src/js/zarr_file.js) with the pyodide `_zarrFile` implementation, and
// executes a list of operations against it. All assertions live in the
// Python test suite (tests/test_file_abstraction_pyodide.py); this script
// only executes operations and reports raw results/errors as JSON.
//
// Usage: node pyodide_driver.mjs <path-to-zarr_file.js> <path-to-repo-src>
// Input (stdin): {"base_url": "...", "ops": [{"method": ..., "args": [...], "post": ...}, ...]}
// Output (stdout): {"results": [{"ok": true, "value": ...} | {"ok": false, "error": "..."}]}

import * as nodeModule from 'node:module';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { resolve } from './loader.mjs';

if (typeof nodeModule.registerHooks === 'function') {
  nodeModule.registerHooks({ resolve });
} else {
  nodeModule.register('./loader.mjs', import.meta.url);
}

const [zarrFileJsPath, repoSrcPath] = process.argv.slice(2);
if (!zarrFileJsPath || !repoSrcPath) {
  console.error('Usage: node pyodide_driver.mjs <path-to-zarr_file.js> <path-to-repo-src>');
  process.exit(2);
}

const { loadPyodide } = await import('pyodide');
const { ZarrFile } = await import(pathToFileURL(zarrFileJsPath).href);

async function main() {
  const input = JSON.parse(readFileSync(0, 'utf-8'));
  const { base_url: baseUrl, ops } = input;

  const zarrFileJs = new ZarrFile();
  if (baseUrl) {
    await zarrFileJs.init_from_url(baseUrl);
    // init_from_url() itself doesn't flip the ready flag (only the init_file()
    // wrapper in zarr_file.js does) so we set it directly, as init_file() would.
    zarrFileJs.ready = true;
  }

  const pyodide = await loadPyodide({
    // keep stdout clean for our own JSON-on-stdout protocol below
    stdout: (msg) => process.stderr.write(msg + '\n'),
    stderr: (msg) => process.stderr.write(msg + '\n'),
  });
  await pyodide.loadPackage('numpy');
  pyodide.mountNodeFS('/repo_src', repoSrcPath);
  pyodide.globals.set('zarr_js', zarrFileJs);
  pyodide.globals.set('js_fixtures', {
    null_val: null,
    nested_nulls: { arr: [null, 0.5, 0.4], inner: { x: null, y: 'ok' }, u: undefined },
    boxed_primitives: [new String('hello'), new Number(42), new Boolean(true), Object(7n)],
    bigint_vals: { small: 42n, large: 9007199254740993n },
    version_arr: [0, 2, 0],
    opaque_fn: () => 123,
  });
  pyodide.globals.set('ops_json', JSON.stringify(ops));

  const resultsJson = await pyodide.runPythonAsync(`
import sys
import types
if '/repo_src' not in sys.path:
    sys.path.insert(0, '/repo_src')

import json
import numpy as np
import pyodide
import pyodide.ffi
import brimfile as brim
from brimfile.file_abstraction import _AbstractFile, _async_getitem

_DRIVER_FUNCTIONS = {'_run_ops', '_find_js_leaks', '<module>'}

def _find_js_leaks(obj, path='root', seen=None):
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return []
    if isinstance(obj, pyodide.ffi.JsProxy):
        return [f'{path}: {type(obj).__module__}.{type(obj).__qualname__}']
    if hasattr(pyodide.ffi, 'JsNull') and isinstance(obj, pyodide.ffi.JsNull):
        return [f'{path}: pyodide.ffi.JsNull']
    if hasattr(pyodide.ffi, 'JsBigInt') and isinstance(obj, pyodide.ffi.JsBigInt):
        return [f'{path}: pyodide.ffi.JsBigInt']
    if isinstance(obj, (str, bytes, int, float, bool, type(None), types.ModuleType)):
        return []
    seen.add(oid)
    leaks = []
    if isinstance(obj, np.ndarray):
        if obj.base is not None:
            leaks.extend(_find_js_leaks(obj.base, f'{path}.base', seen))
        if obj.dtype == object:
            for idx, item in enumerate(obj.flat):
                leaks.extend(_find_js_leaks(item, f'{path}.flat[{idx}]', seen))
        return leaks
    if isinstance(obj, dict):
        for k, v in obj.items():
            leaks.extend(_find_js_leaks(k, f'{path}.key({k!r})', seen))
            leaks.extend(_find_js_leaks(v, f'{path}[{k!r}]', seen))
    elif isinstance(obj, (list, tuple, set)):
        for idx, item in enumerate(obj):
            leaks.extend(_find_js_leaks(item, f'{path}[{idx}]', seen))
    elif isinstance(obj, BaseException):
        leaks.extend(_find_js_leaks(obj.__cause__, f'{path}.__cause__', seen))
        leaks.extend(_find_js_leaks(obj.__context__, f'{path}.__context__', seen))
        tb = obj.__traceback__
        frame_idx = 0
        while tb is not None:
            fn_name = tb.tb_frame.f_code.co_name
            if fn_name not in _DRIVER_FUNCTIONS:
                for k, v in tb.tb_frame.f_locals.items():
                    if k != 'self':
                        leaks.extend(_find_js_leaks(v, f'{path}.tb[{frame_idx}:{fn_name}].{k}', seen))
            tb = tb.tb_next
            frame_idx += 1
    elif hasattr(obj, '__dict__'):
        for k, v in obj.__dict__.items():
            if k != '_zarr_js':
                leaks.extend(_find_js_leaks(v, f'{path}.{k}', seen))
    return leaks

_f = _AbstractFile(zarr_js, filename="pyodide_test", version=None)

async def _run_ops(ops):
    results = []
    for op in ops:
        target = op.get('target', 'abstract_file')
        method = op.get('method')
        args = op.get('args', [])
        post = op.get('post')
        leaks = []
        try:
            if target == 'abstract_file':
                fn = getattr(_f, method)
                res = fn(*args)
                if hasattr(res, '__await__'):
                    res = await res
                leaks.extend(_find_js_leaks(res, 'res'))
                if post == 'to_list':
                    data = await _async_getitem(res, Ellipsis)
                    leaks.extend(_find_js_leaks(data, 'data'))
                    res = np.asarray(data).tolist()
                elif post == 'dtype_and_list':
                    slice_arg = op.get('slice')
                    if slice_arg is None:
                        idx = Ellipsis
                    else:
                        idx = tuple(
                            slice(s[0], s[1]) if isinstance(s, list) else s
                            for s in slice_arg
                        )
                    data = await _async_getitem(res, idx)
                    leaks.extend(_find_js_leaks(data, 'data'))
                    arr = np.asarray(data)
                    res = {
                        'dtype': str(arr.dtype),
                        'shape': list(res.shape),
                        'shape_is_tuple': isinstance(res.shape, tuple),
                        'values': arr.tolist(),
                    }
                elif post == 'shape':
                    res = list(res.shape)
                elif post == 'list':
                    res = list(res)
                elif post == 'sorted_list':
                    res = sorted(list(res))
            elif target == 'pyodide_version':
                res = pyodide.__version__
            elif target == 'jsproxy_to_py':
                fixture_name = args[0]
                raw = getattr(js_fixtures, fixture_name)
                res = _AbstractFile.JsProxy_to_py(raw)
                leaks.extend(_find_js_leaks(res, 'converted'))
            elif target == 'init_abstract_file_from_js':
                af_null = _AbstractFile(
                    zarr_js,
                    getattr(js_fixtures, 'null_val'),
                    version=getattr(js_fixtures, 'null_val'),
                )
                af_arr = _AbstractFile(
                    zarr_js,
                    getattr(js_fixtures, 'boxed_primitives')[0],
                    version=getattr(js_fixtures, 'version_arr'),
                )
                leaks.extend(_find_js_leaks(af_null, 'af_null'))
                leaks.extend(_find_js_leaks(af_arr, 'af_arr'))
                res = {
                    'null_filename': af_null.filename,
                    'null_version': af_null.version,
                    'boxed_filename': af_arr.filename,
                    'arr_version': list(af_arr.version),
                    'arr_version_is_tuple': isinstance(af_arr.version, tuple),
                }
            elif target == 'file_with_raw_jsproxy':
                res = brim.File(zarr_js)
                leaks.extend(_find_js_leaks(res, 'file'))
            elif target == 'brim_file_workflow':
                coord = tuple(op.get('coord', [0, 0, 0]))
                bf = brim.File(_f)
                leaks.extend(_find_js_leaks(bf, 'File'))
                val_errs = bf.validate()
                leaks.extend(_find_js_leaks(val_errs, 'validate'))
                dgs = bf.list_data_groups(retrieve_custom_name=True)
                leaks.extend(_find_js_leaks(dgs, 'list_data_groups'))
                d = bf.get_data(0)
                leaks.extend(_find_js_leaks(d, 'Data'))
                md = d.get_metadata()
                all_md = md.all_to_dict(validate=True, include_missing=True)
                leaks.extend(_find_js_leaks(all_md, 'all_to_dict'))
                spec = d.get_spectrum_in_image(coord)
                leaks.extend(_find_js_leaks(spec, 'get_spectrum_in_image'))
                psd_map = d.get_PSD_as_spatial_map()
                leaks.extend(_find_js_leaks(psd_map, 'get_PSD_as_spatial_map'))
                ar = d.get_analysis_results(0)
                leaks.extend(_find_js_leaks(ar, 'AnalysisResults'))
                img, px = ar.get_image(
                    brim.AnalysisResults.Quantity.Shift,
                    brim.AnalysisResults.PeakType.average,
                )
                leaks.extend(_find_js_leaks((img, px), 'get_image'))
                all_q = ar.get_all_quantities_in_image(coord)
                leaks.extend(_find_js_leaks(all_q, 'get_all_quantities_in_image'))
                has_cal = False
                try:
                    cal = d.get_calibration()
                    leaks.extend(_find_js_leaks(cal, 'Calibration'))
                    cal_spec = cal.get_spectrum_at_coor(coord)
                    leaks.extend(_find_js_leaks(cal_spec, 'get_spectrum_at_coor'))
                    has_cal = True
                except ValueError:
                    pass
                bf.close()
                res = {
                    'data_groups': dgs,
                    'shift_shape': list(img.shape),
                    'quantities': sorted(all_q.keys()),
                    'has_calibration': has_cal,
                    'validation_error_count': len(val_errs),
                }
            else:
                raise ValueError(f'Unknown target: {target}')
            results.append({'ok': True, 'value': res, 'js_leaks': leaks})
        except Exception as e:
            leaks.extend(_find_js_leaks(e, 'exc'))
            results.append({'ok': False, 'error': f'{type(e).__name__}: {e}', 'js_leaks': leaks})
    return results

results = await _run_ops(json.loads(ops_json))
json.dumps(results)
`);

  process.stdout.write('<<<RESULT>>>\n' + resultsJson);
}

main().catch((err) => {
  process.stderr.write(String((err && err.stack) || err) + '\n');
  process.exit(1);
});
